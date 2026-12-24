"""The fixed Next template must be selected before native tokenizer startup."""
import asyncio
import json
from pathlib import Path
from omni_flow.control_flow import native
from omni_flow.compute_flow.entry.transforms import transform
from types import SimpleNamespace

import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from omni_flow.compute_flow.entry.preprocess.tokenizer import initialize_preprocessing
from omni_flow.examples.longcat_next.role_impl.sglang_backend_next_request import (
    NextRequestParser,
)


@pytest.fixture
def parser_and_source():
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    backend = Tokenizer(models.BPE({value: i for i, value in enumerate(alphabet)}, []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    source = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        chat_template="checkpoint template intentionally differs",
        additional_special_tokens=["<longcat_img_start>", "<longcat_audiogen_start>", "<longcat_img_pad>", "<longcat_audio_pad>"],
    )
    parser = NextRequestParser(
        SimpleNamespace(max_running_requests=4, config={}), {},
        tokenizer=source, model_config={},
    )
    initialize_preprocessing(parser)
    try:
        yield parser, source
    finally:
        parser.close()


@pytest.mark.parametrize("content", [
    "Hello 中文🙂",
    [{"type": "image"}, {"type": "text", "text": "Describe"}],
    [{"type": "audio"}, {"type": "text", "text": "Transcribe"}],
    [{"type": "image"}, {"type": "audio"}, {"type": "text", "text": "Both"}],
    "Draw a cat<longcat_img_start>",
    "Say hello<longcat_audiogen_start>",
])
def test_startup_template_matches_previous_per_request_rendering(parser_and_source, content):
    parser, source = parser_and_source
    messages = [{"role": "user", "content": content}]
    template = (Path(__file__).parents[1] / "chat_tmp.jinja").read_text()
    tokenizer = parser._get_tokenizer()
    # Compare text too: token equality alone can hide rendering differences.
    for tokenize in (False, True):
        expected = source.apply_chat_template(
            messages, chat_template=template, tokenize=tokenize, add_generation_prompt=True, return_dict=False,
        )
        assert tokenizer.apply_chat_template(
            messages, tokenize=tokenize, add_generation_prompt=True,
        ) == expected
    expected_ids = source.apply_chat_template(
        messages, chat_template=template, tokenize=True, add_generation_prompt=True, return_dict=False,
    )
    # Runtime graph parsing is exercised below; this checks exported template assets.
    assert tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True) == expected_ids
    assert source.chat_template == "checkpoint template intentionally differs"


def test_image_size_injection_keeps_generation_suffix_and_budget(parser_and_source):
    parser, source = parser_and_source
    messages = [{"role": "user", "content": "Draw<longcat_img_start>"}]
    request = {
        "input_extra_infos": {"gen_image": True, "token_w": 18, "token_h": 18},
        "sampling_params": {"max_new_tokens": 324},
    }
    expected = source.apply_chat_template(
        messages, chat_template=(Path(__file__).parents[1] / "chat_tmp.jinja").read_text(), tokenize=True,
        add_generation_prompt=True, return_dict=False,
    )
    size = source.encode("<longcat_img_token_size>18 18</longcat_img_token_size>", add_special_tokens=False)
    request["messages"] = messages
    name, config = parser.native_graph_config()
    frames = asyncio.run(transform(native().RustImplementation(name.replace("parse_request", "prepare_request"), config), {"input_request":request}))
    assert frames[-1]["full_text_ids"] == expected[:-1] + size + expected[-1:]
    assert json.loads(frames[-1]["sampling_params"])["max_new_tokens"] == 342
    assert frames[-1]["llm_img_gate"] is True
    assert "llm_aud_gate" not in frames[-1] and "llm_text_gate" not in frames[-1]
    assert request["sampling_params"]["max_new_tokens"] == 324
