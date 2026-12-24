from omni_flow.examples.hunyuan_image3_pipeline.role_impl.hunyuan_image3_llm import (
    HunyuanImage3LlmBackend,
)


def _backend():
    return HunyuanImage3LlmBackend.__new__(HunyuanImage3LlmBackend)


def test_generate_request_is_prepared_in_llm_backend():
    backend = _backend()
    source = "file:///shared/reference.png"
    prepared = backend._prepare_hunyuan_request({
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": source}},
                {"type": "text", "text": "make it warmer"},
            ],
        }],
        "diffusion_params": {
            "height": 768,
            "width": 1024,
            "guidance_scale": 2.5,
        },
        "_hunyuan_flow": {"task": "generate", "bot_task": "image"},
    })

    assert prepared["messages"][0]["content"][0]["image_url"]["url"] == source
    assert prepared["raw_text"] is False
    assert prepared["sampling_params"] == {"max_new_tokens": 1}
    assert prepared["input_extra_infos"]["mode"] == "gen_image"
    assert prepared["input_extra_infos"]["cfg_factor"] == 2
    assert prepared["diffusion_params"]["num_inference_steps"] == 50


def test_understand_request_builds_legacy_text_prompt_downstream():
    backend = _backend()
    prepared = backend._prepare_hunyuan_request({
        "messages": [{"role": "user", "content": "describe this"}],
        "sampling_params": {"max_new_tokens": 32},
        "_hunyuan_flow": {"task": "understand"},
    })

    assert prepared["raw_text"] is True
    assert prepared["sampling_params"] == {"max_new_tokens": 32}
    text = prepared["messages"][0]["content"][0]["text"]
    assert "describe this" in text


def test_auto_image_defaults_are_selected_downstream(monkeypatch):
    backend = _backend()
    class _ImageProcessor:
        @staticmethod
        def build_gen_image_info(image_size, **_):
            assert image_size == (720, 1280)
            return type("_Info", (), {"image_height": 768, "image_width": 1024})()

    backend._ensure_hunyuan_chat_helpers = lambda: (object(), _ImageProcessor())
    from omni_flow.examples.hunyuan_image3_pipeline.role_impl.modeling import (
        hunyuan_image3_chat,
    )

    monkeypatch.setattr(
        hunyuan_image3_chat,
        "peek_image_size",
        lambda _: (720, 1280),
    )
    prepared = backend._prepare_hunyuan_request({
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "file:///shared/input.png"}},
                {"type": "text", "text": "make it cinematic"},
            ],
        }],
        "diffusion_params": {},
        "_hunyuan_flow": {
            "task": "auto_llm",
            "bot_task": "think_recaption",
        },
    })

    assert prepared["diffusion_params"]["height"] == 768
    assert prepared["diffusion_params"]["width"] == 1024
    assert prepared["input_extra_infos"]["height"] == 768
    assert prepared["input_extra_infos"]["width"] == 1024
    assert prepared["input_extra_infos"]["system_prompt"]


def test_text_to_image_carries_the_same_default_prompt_into_auto_dit(monkeypatch):
    backend = _backend()
    tokenizer = object()
    class _ImageProcessor:
        @staticmethod
        def build_gen_image_info(image_size, **_):
            return type(
                "_Info", (),
                {"image_height": image_size[0], "image_width": image_size[1]},
            )()

    processor = _ImageProcessor()
    backend._ensure_hunyuan_chat_helpers = lambda: (tokenizer, processor)
    backend._extract_cot_text = lambda tk, tokens, task: "rewritten caption"

    from omni_flow.examples.hunyuan_image3_pipeline.role_impl.modeling import (
        hunyuan_image3_chat,
    )

    monkeypatch.setattr(
        hunyuan_image3_chat,
        "resolve_image_size_from_ratio_token",
        lambda tk, ip, token: (720, 1280),
    )
    common = {
        "messages": [{"role": "user", "content": "draw a scene"}],
        "diffusion_params": {"height": 1024, "width": 1024},
    }
    llm_request = backend._prepare_hunyuan_request({
        **common,
        "_hunyuan_flow": {
            "task": "auto_llm",
            "bot_task": "think_recaption",
        },
    })
    dit_request = backend._prepare_hunyuan_request({
        **common,
        "_hunyuan_flow": {
            "task": "auto_dit",
            "bot_task": "think_recaption",
            "cot_tokens": [10, 20, 30],
        },
    })

    assert dit_request["input_extra_infos"]["system_prompt"] == (
        llm_request["input_extra_infos"]["system_prompt"]
    )


def test_auto_dit_ratio_and_cot_are_interpreted_downstream(monkeypatch):
    backend = _backend()
    tokenizer = object()
    processor = object()
    backend._ensure_hunyuan_chat_helpers = lambda: (tokenizer, processor)
    backend._extract_cot_text = lambda tk, tokens, task: "rewritten caption"

    from omni_flow.examples.hunyuan_image3_pipeline.role_impl.modeling import (
        hunyuan_image3_chat,
    )

    monkeypatch.setattr(
        hunyuan_image3_chat,
        "resolve_image_size_from_ratio_token",
        lambda tk, ip, token: (720, 1280),
    )
    prepared = backend._prepare_hunyuan_request({
        "messages": [{"role": "user", "content": "draw"}],
        "diffusion_params": {"height": 1024, "width": 1024},
        "_hunyuan_flow": {
            "task": "auto_dit",
            "bot_task": "think_recaption",
            "cot_tokens": [10, 20, 30],
        },
    })

    assert prepared["diffusion_params"]["height"] == 720
    assert prepared["diffusion_params"]["width"] == 1280
    assert prepared["input_extra_infos"]["bot_task"] == "image"
    assert prepared["input_extra_infos"]["cot_text"] == "rewritten caption"


def test_auto_dit_finds_ratio_before_trailing_batched_tokens(monkeypatch):
    backend = _backend()
    tokenizer = object()
    processor = object()
    backend._ensure_hunyuan_chat_helpers = lambda: (tokenizer, processor)
    backend._extract_cot_text = lambda tk, tokens, task: "rewritten caption"

    from omni_flow.examples.hunyuan_image3_pipeline.role_impl.modeling import (
        hunyuan_image3_chat,
    )

    monkeypatch.setattr(
        hunyuan_image3_chat,
        "resolve_image_size_from_ratio_token",
        lambda tk, ip, token: (720, 1280) if token == 128044 else None,
    )
    prepared = backend._prepare_hunyuan_request({
        "messages": [{"role": "user", "content": "draw"}],
        "diffusion_params": {"height": 1024, "width": 1024},
        "_hunyuan_flow": {
            "task": "auto_dit",
            "bot_task": "think_recaption",
            "cot_tokens": [101, 128044, 334, 1811],
        },
    })

    assert prepared["diffusion_params"]["height"] == 720
    assert prepared["diffusion_params"]["width"] == 1280


def test_entry_parser_initializes_and_requires_startup_assets():
    from types import SimpleNamespace
    from omni_flow.examples.hunyuan_image3_pipeline.role_impl.hunyuan_image3_llm_request import HunyuanImage3RequestParser
    parser = object.__new__(HunyuanImage3RequestParser)
    parser.request_model_options = SimpleNamespace(model_path="test-checkpoint")
    def unavailable():
        raise RuntimeError("checkpoint assets unavailable")
    parser._ensure_hunyuan_chat_helpers = unavailable
    import pytest
    with pytest.raises(RuntimeError, match="checkpoint assets unavailable"):
        parser.initialize_request_assets()
    assert parser._is_hunyuan_image3
    assert parser._hyi3_model_path == "test-checkpoint"


def test_cond_image_size_preserves_local_media_read_authority():
    import io
    from PIL import Image
    from omni_flow.data_flow.client.media import LocalizedMediaUri
    from omni_flow.examples.hunyuan_image3_pipeline.role_impl.modeling.hunyuan_image3_chat import _extract_cond_image_urls
    from omni_flow.data_flow.client.media import read_media_bytes
    buffer = io.BytesIO()
    Image.new("RGB", (23, 17)).save(buffer, format="PNG")
    data = buffer.getvalue()
    class Scope:
        def read(self, uri):
            return data
    source = LocalizedMediaUri("omniflow-media://v2/test", Scope())
    urls = _extract_cond_image_urls([{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": source}}]}])
    assert urls[0] is source
    assert read_media_bytes(urls[0]) == data


def test_structured_compiler_is_not_wrapped_as_a_text_template(monkeypatch):
    from omni_flow.examples.hunyuan_image3_pipeline.role_impl.hunyuan_image3_llm_request import HunyuanImage3RequestParser
    from omni_flow.examples.hunyuan_image3_pipeline.role_impl.modeling import hunyuan_image3_chat
    from omni_flow.compute_flow.entry.preprocess import tokenizer as native_tokenizer
    from types import SimpleNamespace
    parser = object.__new__(HunyuanImage3RequestParser)
    parser.request_model_options = SimpleNamespace(model_path="test-checkpoint")
    compiler, processor = object(), object()
    monkeypatch.setattr(hunyuan_image3_chat, "load_hunyuan_tokenizer", lambda path: compiler)
    monkeypatch.setattr(hunyuan_image3_chat, "load_hunyuan_processor", lambda path: processor)
    def reject(*args, **kwargs):
        raise AssertionError("structured layout compiler is not a text renderer")
    monkeypatch.setattr(native_tokenizer, "request_tokenizer", reject)
    exported = []
    monkeypatch.setattr(hunyuan_image3_chat, "native_prompt_compiler", lambda tk: exported.append(tk))
    parser.initialize_request_assets()
    assert exported == [compiler]
    assert parser._ensure_hunyuan_chat_helpers() == (compiler, processor)


def test_flow_lowering_preserves_native_grammar_sampling_contract():
    import json
    backend = _backend()
    for task in ("generate", "understand"):
        prepared = backend._prepare_hunyuan_request({
            "messages": [{"role": "user", "content": "describe"}],
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "answer", "schema": {"type": "object", "properties": {"answer": {"type": "string"}}}}},
            "_hunyuan_flow": {"task": task},
        })
        schema = prepared["sampling_params"]["json_schema"]
        if isinstance(schema, str): schema = json.loads(schema)
        assert schema["properties"]["answer"] == {"type": "string"}
        assert "json_schema" not in prepared


def test_flow_lowering_rejects_competing_grammar_before_model_compilation():
    import pytest
    with pytest.raises(ValueError):
        _backend()._prepare_hunyuan_request({
            "messages": [{"role": "user", "content": "describe"}],
            "sampling_params": {"regex": ".*", "ebnf": 'root ::= "x"'},
            "_hunyuan_flow": {"task": "generate"},
        })


def test_native_request_message_selection_keeps_media_authority():
    from omni_flow.data_flow.client.media import LocalizedMediaUri, read_media_bytes
    from omni_flow.examples.hunyuan_image3_pipeline.role_impl.hunyuan_image3_llm_request import _build_hunyuan_chat_prompt
    class Scope:
        def read(self, uri):
            return b"original owner"
    source = LocalizedMediaUri("omniflow-media://v2/test", Scope())
    image = {"type": "image_url", "image_url": {"url": source}}
    messages = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": [image]},
        {"role": "user", "content": [{"type": "text", "text": "second"}]},
    ]
    flattened = _backend()._flatten_for_single_turn(messages)
    assert flattened[0]["content"][0] is image
    assert flattened[0]["content"][1]["text"] == "first\nsecond"
    request = {"messages": flattened}
    assert _build_hunyuan_chat_prompt(request) is request
    assert request["messages"][0]["content"][1] is image
    assert request["image_url"]["url"] is source
    assert read_media_bytes(request["image_url"]["url"]) == b"original owner"
    prompt = request["messages"][0]["content"][0]["text"]
    assert prompt.count("<img>") == 1024
    assert prompt.endswith("<eoi>first\nsecond\n\nAssistant:")


def test_native_generation_cfg_and_sampling_defaults():
    backend = _backend()
    for distilled, guidance, expected in [(False, 2.5, 2), (True, 2.5, 1), (False, 1.0, 1)]:
        request = backend._prepare_hunyuan_request({
            "messages": [{"role": "user", "content": "draw"}],
            "diffusion_params": {"cfg_distilled": distilled, "guidance_scale": guidance},
            "sampling_params": {"regex": "[a-z]+", "temperature": 0.2},
            "_hunyuan_flow": {"task": "generate"},
        })
        assert request["input_extra_infos"]["cfg_factor"] == expected
        assert request["sampling_params"] == {"regex": "[a-z]+", "max_new_tokens": 1}
        assert request["diffusion_params"]["seed"] == 42


def test_joint_frame_keeps_original_media_capability():
    from omni_flow.data_flow.client.media import LocalizedMediaUri
    import base64
    import json
    owner = {"epoch": 1, "id": 1}
    descriptor = {
        "source": {"owner": owner, "request": 1, "name": "media",
                   "binding": {"owner": owner, "name": "media", "generation": 1},
                   "allocation": {"location": {"endpoint": "host", "epoch": 1, "pool": "tmp",
                       "storage": {"medium": "host", "numa": None, "pinned": False}},
                       "slot": 0, "generation": 1, "bytes": 8},
                   "spec": {"dtype": "u8", "shape": [8], "strides": []},
                   "endpoint": "host", "remote_address": None},
        "kind": "image", "mime_type": "image/png", "byte_length": 8, "media_id": "test-image",
    }
    uri = "omniflow-media://v2/" + base64.urlsafe_b64encode(json.dumps(descriptor).encode()).decode().rstrip("=")
    source = LocalizedMediaUri(uri, object())
    backend = _backend()
    backend._fixed_joint_sep_id = lambda: 9
    result = {}
    backend._assemble_composite_frame(
        ret=result, modality="cond_joint_image", run_start=0, run_token_ids=[7, 9, 7],
        payload={"url": source, "vae_end": 1, "vit_start": 2,
                 "vae_token_h": 1, "vae_token_w": 1, "vit_token_h": 1, "vit_token_w": 1},
    )
    assert result["vae_image"] is source
    assert result["vit_image"] is source


def test_native_system_prompt_selection_matches_checkpoint_assets():
    from omni_flow.examples.hunyuan_image3_pipeline.role_impl.hunyuan_image3_llm_request import _request_policy
    from omni_flow.examples.hunyuan_image3_pipeline.hunyuan_image_3_hf.system_prompt import get_system_prompt
    policy = _request_policy()
    for selector in ("None", "en_unified", "en_vanilla", "en_recaption", "en_think_recaption", "dynamic", "custom", "unsupported"):
        for bot in ("image", "think", "recaption", "think_recaption"):
            try:
                expected = get_system_prompt(selector, bot, None) or None
            except NotImplementedError:
                expected = None
            result = policy.transform({"operation": "plan", "flow": {
                "task": "auto_llm", "bot_task": bot, "use_system_prompt": selector},
                "has_images": False, "messages": []})
            assert result["system_prompt"] == expected
    for images in (False, True):
        result = policy.transform({"operation": "plan", "flow": {
            "task": "auto_dit", "bot_task": "think_recaption", "system_prompt": "explicit"},
            "has_images": images, "messages": []})
        assert result["system_prompt"] == "explicit"
        assert result["infer_align_image_size"] is images
