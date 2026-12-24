"""Startup contracts for native HTTP; terminal semantics run through real graph
owners in control_flow/tests/test_hunyuan_native_http.py and native policy tests.
"""
import pytest
from omni_flow.examples.hunyuan_image3_pipeline.e2e.entry import Entry, _native_http_config


def test_default_http_protocols_share_one_native_handler():
    class Harness(Entry):
        def bind_rust_implementation(self,name,config,*,graph_names):
            self.bound=(name,config,graph_names)
            from types import SimpleNamespace
            return SimpleNamespace(require_native_framework=lambda: None)
    entry=object.__new__(Harness)
    entry._output_codec_configs={}
    assert entry._handle_http_request is entry._handle_openai_chat
    assert entry.bound[0]=='hunyuan.http'
    assert set(entry.bound[2])=={'understand','generate','auto_llm','auto_dit'}


def test_instance_and_inherited_http_overrides_are_preserved():
    custom=object()
    entry=object.__new__(Entry)
    entry._handle_http_request=custom
    assert entry._handle_openai_chat is custom
    entry._handle_openai_chat=object()
    assert entry._handle_openai_chat is not custom
    class Custom(Entry):
        async def _handle_http_request(self,request):return request
    assert Custom._handle_http_request is not Entry._handle_http_request
    instance=object.__new__(Custom)
    assert instance._handle_openai_chat.__func__ is Custom._handle_http_request


@pytest.mark.parametrize('name',['graph_http_cancel_session_ids','_materialize_graph_http_fields','_openai_media_part'])
def test_native_route_rejects_unmigrated_business_hooks(name):
    entry=object.__new__(Entry)
    setattr(entry,name,lambda *args: None)
    with pytest.raises(TypeError,match='cannot preserve Python override'):
        entry._handle_http_request


def test_old_dispatch_override_cannot_be_silently_bypassed():
    entry=object.__new__(Entry)
    entry._dispatch_understand=lambda *args:None
    with pytest.raises(TypeError,match='_dispatch_understand'):
        _native_http_config(entry)
