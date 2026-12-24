"""Entry reuses SGLang utilities independently of the LLM engine selector."""
import builtins
from copy import deepcopy
from types import SimpleNamespace

import pytest

from omni_flow.compute_flow.entry.preprocess.chat_template import (
    detect_jinja_template_content_format, process_messages,
)
from omni_flow.compute_flow.entry.preprocess.runtime import RequestParser


@pytest.fixture
def reject_engines(monkeypatch):
    original = builtins.__import__
    def guarded(name, *args, **kwargs):
        if name.split('.')[0] in {'sglang', 'tokenspeed'}:
            raise AssertionError(f'Entry imported generation runtime: {name}')
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', guarded)


@pytest.mark.parametrize('engine', ['sglang'])
def test_parser_with_supplied_assets_does_not_import_engine(reject_engines, monkeypatch, engine):
    monkeypatch.setenv('OMNI_FLOW_LLM_ENGINE', engine)
    parser = RequestParser(SimpleNamespace(), {}, model_config={}, tokenizer=object())
    assert not hasattr(parser, "llm_engine")
    monkeypatch.setenv('OMNI_FLOW_LLM_ENGINE', 'sglang')
    assert not hasattr(parser, "llm_engine")


@pytest.mark.parametrize(('template', 'expected'), [
    ("{% for part in message.content %}{{part.text}}{% endfor %}", 'openai'),
    ("{% for part in msg['content']|list %}{{part}}{% endfor %}", 'openai'),
    ("{{ message.content }}", 'string'),
    ("{{ image }}", 'openai'),
])
def test_template_analysis_reuses_sglang(template, expected):
    assert detect_jinja_template_content_format(template) == expected


def test_media_keeps_identity_options_and_order_without_engine(reject_engines):
    image = {'url': 'image://one', 'id': 'i1', 'detail': 'high', 'content_hash': 'hash'}
    video = {'url': 'video://one', 'id': 'v1', 'fps': 2, 'max_dynamic_patch': 4}
    audio = {'url': 'audio://one', 'id': 'a1'}
    messages = [{'role': 'user', 'content': [
        {'type': 'input_text', 'text': 'hello'},
        {'type': 'image_url', 'image_url': image},
        {'type': 'video_url', 'video_url': video},
        {'type': 'audio_url', 'audio_url': audio},
        {'type': 'tool_reference', 'name': 'tool'},
    ]}]
    original = deepcopy(messages)
    rendered, images, videos, audios = process_messages(messages, 'openai')
    assert rendered == [{'role': 'user', 'content': [
        {'type': 'text', 'text': 'hello'}, {'type': 'image'},
        {'type': 'video'}, {'type': 'audio'}, {'type': 'tool_reference', 'name': 'tool'},
    ]}]
    assert (images, videos, audios) == ([image], [video], [audio])
    assert messages == original
    assert process_messages(messages, 'string') == ([{'role': 'user', 'content': 'hello'}], [], [], [])


def test_invalid_media_is_rejected_before_placeholder_render(reject_engines):
    with pytest.raises(ValueError, match='nonempty url'):
        process_messages([{'content': [{'type': 'image_url', 'image_url': {}}]}], 'openai')


@pytest.mark.parametrize('engine', ['sglang'])
def test_entry_tokenizer_remains_sglang(monkeypatch, engine):
    import sys
    monkeypatch.setenv('OMNI_FLOW_LLM_ENGINE', engine)
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast
    source = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(
        models.WordLevel({"[UNK]": 0}, unk_token="[UNK]")), unk_token="[UNK]")
    calls = []
    def get_tokenizer(*args, **kwargs):
        calls.append((args, kwargs))
        return source
    expected_module = (
        'tokenspeed.runtime.utils.hf_transformers_utils'
        if engine == 'tokenspeed'
        else 'sglang.srt.hf_transformers.tokenizer'
    )
    forbidden_root = 'sglang' if engine == 'tokenspeed' else 'tokenspeed'
    monkeypatch.setitem(sys.modules, expected_module, SimpleNamespace(get_tokenizer=get_tokenizer))
    original = builtins.__import__
    def guarded(name, *args, **kwargs):
        if name.split('.')[0] == forbidden_root:
            raise AssertionError(f'Entry imported LLM engine: {name}')
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', guarded)
    parser = RequestParser(SimpleNamespace(), {'backend_params': {
        'model_path': 'model', 'tokenizer_path': 'tokenizer',
        'revision': 'model-revision', 'tokenizer_revision': 'tokenizer-revision',
    }}, model_config={})
    tokenizer = parser._get_tokenizer()
    assert tokenizer._source is source
    assert tokenizer.encode("unknown") == [0]
    tokenizer.close()
    args, kwargs = calls[-1]
    assert args == ('tokenizer',)
    assert kwargs['tokenizer_revision'] == 'tokenizer-revision'
    assert 'architectures' not in kwargs
