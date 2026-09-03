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
