"""The example declares output semantics; real native HTTP tests own timing checks."""
from omni_flow.compute_flow.entry import EntryImpl
from omni_flow.compute_flow.entry.native_route import PreparedChatHttpRoute
from omni_flow.examples.longcat_next.entry import Entry


def test_terminal_media_uses_native_graph_result_binding():
    assert Entry._handle_http_request is EntryImpl._handle_http_request
    assert isinstance(Entry._handle_openai_chat, PreparedChatHttpRoute)
    assert Entry.OUTPUT_PROTOCOLS['send_request']['terminal_fields'] == [
        {'name': 'image_file'}, {'name': 'audio_file'}]
    assert Entry._handle_openai_chat.chat_options['media_frame_kinds'] == ['finish']
    # test_next_native_http.py exercises successful system completion, failed
    # decoder and unfinished graph timeout through real native HTTP owners.


def test_native_media_binding_rejects_an_unmigrated_business_override():
    import pytest
    from omni_flow.examples.longcat_next.entry import _REQUEST_CONVERTER
    entry=object.__new__(Entry)
    entry.config={}
    entry._openai_media_part=lambda value: {'custom':value}
    with pytest.raises(TypeError,match='requires an explicit Rust transform'):
        entry._native_graph_http_route('prepared_chat',lambda *_args:None,prepare=_REQUEST_CONVERTER)
