"""Identity travels inside media fields; HTTP, graph and encoders need no ID edge."""
import copy
import pickle
from types import SimpleNamespace

import pytest

from omni_flow.control_flow.tests.fixtures.reference_cases.media_preprocess import prepare_request_media
from omni_flow.compute_flow.encoder.cache import normalize_cache_json_value
from omni_flow.control_flow import native


def request(field, value, **extra):
    return {"input_request": {"messages": [{"role": "user", "content": [
        {"type": field, field: {"url": value, **extra}},
    ]}]}}


def payload(result, field):
    return result["input_request"]["messages"][0]["content"][0][field]


@pytest.mark.parametrize("field", ["image_url", "audio_url", "video_url"])
def test_url_is_not_downloaded_or_staged_and_id_survives_process_and_graph(field):
    class Scopes:
        def stage(self, *args):
            raise AssertionError("a URL must not allocate or download at parse_request")
    host = SimpleNamespace(stage_media_inputs=Scopes().stage)
    original = request(field, "https://invalid.example/media?signature=x", id="asset:v4")
    result = prepare_request_media(host, SimpleNamespace(), original)
    source = payload(result, field)
    assert type(source) is dict
    assert source["id"] == "asset:v4"
    assert payload(original, field)["id"] == "asset:v4"
    for transported in (copy.deepcopy(source), pickle.loads(pickle.dumps(source))):
        assert transported == source
    first = source
    changed_url = {**first, "url": "https://invalid.example/media?signature=y"}
    assert normalize_cache_json_value(first) == normalize_cache_json_value(changed_url)
    assert normalize_cache_json_value(first) != normalize_cache_json_value({**first, "id": "asset:v5"})
    assert normalize_cache_json_value({"source": first, "fps": 1}) != normalize_cache_json_value({"source": first, "fps": 2})


def test_native_identity_hashes_encoded_source_once_and_separates_uri_domain():
    values = ["data:image/png;base64,YQ==", "data:audio/wav;base64,YQ==", "YQ==", "data:image/png;base64,Yg=="]
    ids = native().request_media_ids(values)
    assert ids[0] == ids[1]
    assert ids[0] != ids[2] and ids[0] != ids[3]
    assert ids == native().request_media_ids(values)


def test_base64_is_one_batch_and_text_data_uri_is_not_media():
    calls = []
    host = SimpleNamespace(stage_media_inputs=lambda key, messages: calls.append(messages) or messages)
    inputs = {"input_request": {"messages": [{"role": "user", "content": [
        {"type": "text", "text": "data:image/png;base64,YQ=="},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,YQ=="}},
        {"type": "input_audio", "input_audio": {"data": "Yg==", "format": "wav", "id": "audio:7"}},
    ]}]}}
    result = prepare_request_media(host, SimpleNamespace(session_id="s", gc_id="r"), inputs)
    assert len(calls) == 1
    assert len(calls[0]) == 2
    content = result["input_request"]["messages"][0]["content"]
    assert type(content[0]["text"]) is str
    assert content[1]["image_url"]["id"].startswith("media:base64:")
    assert content[2]["audio_url"]["id"] == "audio:7"


@pytest.mark.parametrize("identity", ["", 1, "x\n", "x" * 1025])
def test_invalid_explicit_id_rejected_before_any_allocation(identity):
    with pytest.raises(ValueError, match="media id"):
        prepare_request_media(SimpleNamespace(), SimpleNamespace(), request("image_url", "data:image/png;base64,YQ==", id=identity))


def test_nonmedia_input_unchanged():
    value = {"input_request": {"messages": [{"role": "user", "content": "hello"}]}}
    assert prepare_request_media(SimpleNamespace(), SimpleNamespace(), value) is value


@pytest.mark.parametrize("url", ["data:image/png,no-base64", "data:text/plain;base64,YQ==", "data:audio/wav;base64"])
def test_invalid_media_data_uri_rejected_before_publication(url):
    with pytest.raises(ValueError, match="media data URI"):
        prepare_request_media(SimpleNamespace(), SimpleNamespace(), request("image_url", url))
