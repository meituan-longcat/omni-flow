"""Shared parser capabilities: no example names or model-specific fast paths."""
import json
import sys
import threading
from concurrent.futures import Future
from types import SimpleNamespace

import pytest

from omni_flow.compute_flow.llm.request_preparation import (
    _detect_template_content_format, _template_content_format, _split_prompt_ids_into_runs,
)
from omni_flow.compute_flow.entry.preprocess.tokenizer import NativeRequestTokenizer
from omni_flow.compute_flow.entry.preprocess.tests.test_native_tokenizer import tokenizer
from omni_flow_preprocess_rust import BatchTokenizer


def test_template_analysis_cached_by_content_not_model(monkeypatch):
    calls = []
    def detect(template):
        calls.append(template)
        return 'openai' if template == 'media' else 'string'
    monkeypatch.setitem(sys.modules, 'omni_flow.compute_flow.entry.preprocess.chat_template',
        SimpleNamespace(detect_jinja_template_content_format=detect))
    _template_content_format.cache_clear()
    try:
        for _ in range(20):
            assert _detect_template_content_format(SimpleNamespace(chat_template='text')) == 'string'
        assert _detect_template_content_format(SimpleNamespace(chat_template='media')) == 'openai'
        assert calls == ['text', 'media']
        assert _template_content_format.cache_info().maxsize == 128
    finally:
        _template_content_format.cache_clear()


def test_failed_template_analysis_is_not_cached(monkeypatch):
    calls = []
    def detect(template):
        calls.append(template)
        if len(calls) == 1:
            raise ValueError('temporary failure')
        return 'string'
    monkeypatch.setitem(sys.modules, 'omni_flow.compute_flow.entry.preprocess.chat_template',
        SimpleNamespace(detect_jinja_template_content_format=detect))
    _template_content_format.cache_clear()
    try:
        source = SimpleNamespace(chat_template='text')
        assert _detect_template_content_format(source) == 'openai'
        assert _detect_template_content_format(source) == 'string'
        assert len(calls) == 2
    finally:
        _template_content_format.cache_clear()


def test_text_only_fast_path_does_not_scan_tokens_and_preserves_errors():
    class NoScan:
        def __len__(self):
            return 10000
        def __getitem__(self, key):
            raise AssertionError('pure text should not be scanned')
    options = dict(image_data=[], video_data=[], audio_data=[], modality_token_ids={})
    assert _split_prompt_ids_into_runs(NoScan(), **options) == [('text', 0, 10000, None)]
    assert _split_prompt_ids_into_runs([], **options) == []
    with pytest.raises(ValueError, match='image_data'):
        _split_prompt_ids_into_runs([1], **dict(options, image_data=['image']))
    assert _split_prompt_ids_into_runs([1, 9, 2], **dict(options,
        image_data=['image'], modality_token_ids={'image': {9}})) == [
            ('text', 0, 1, None), ('image', 1, 2, 'image'), ('text', 2, 3, None)]


def test_ids_only_avoids_text_mask_and_batch_encoding(monkeypatch):
    native = NativeRequestTokenizer(tokenizer(), max_wait_ms=0)
    try:
        value = native._run({'text': 'hello world'})
        assert value['input_ids'] == [1, 2]
        assert 'text' not in value and 'attention_mask' not in value
        def forbidden(*args, **kwargs):
            raise AssertionError('IDs-only must not allocate BatchEncoding')
        monkeypatch.setattr(native, '_format', forbidden)
        messages = [{'role': 'user', 'content': 'hello world'}]
        assert native.apply_chat_template(messages) == [3, 1, 2]
        assert 'hello world' in native.apply_chat_template(messages, tokenize=False)
    finally:
        native.close()


def test_short_batch_member_published_before_slow_member_finishes():
    source = tokenizer()
    native = BatchTokenizer(source.backend_tokenizer.to_str(), None, 2, 2, 2, 100.0)
    short, long = Future(), Future()
    callback = threading.Event()
    observed = []
    # Both are submitted together; one deliberately large member exposes the
    # barrier. Assert native completion state, not fragile latency thresholds
    # or Future order (which the old implementation could also satisfy).
    small_job = json.dumps({'text': 'hello', 'return_text': False, 'return_attention_mask': False})
    large_job = json.dumps({'text': 'hello world ' * 100000,
        'return_text': False, 'return_attention_mask': False})
    native.process_batch([small_job])
    before = native.stats()['completed']
    def done(_):
        observed.append(native.stats()['completed'] - before)
        callback.set()
    short.add_done_callback(done)
    try:
        native.submit(small_job, short)
        native.submit(large_job, long)
        assert callback.wait(10)
        assert observed == [1]
        assert json.loads(short.result(timeout=1))['input_ids'] == [1]
        assert len(json.loads(long.result(timeout=10))['input_ids']) == 200000
    finally:
        native.close()
