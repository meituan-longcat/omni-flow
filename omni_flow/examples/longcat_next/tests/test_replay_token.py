"""Unit and native HTTP tests for LongCat-Next history-free replay_token."""

import asyncio
import base64
import json
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from omni_flow.compute_flow.entry.preprocess.tokenizer import initialize_preprocessing
from omni_flow.compute_flow.entry.transforms import transform
from omni_flow.control_flow import native
from omni_flow.compute_flow.llm.tts.modeling import hash_audio_code_rows
from omni_flow.data_flow.client.sequence.identity import SEQUENCE_INPUT_HASH_IDS_KEY
from omni_flow.examples.longcat_next.entry import build_openai_envelope
from omni_flow.examples.longcat_next.role_impl.modeling.longcat_next import (
    LongcatNextForCausalLM,
)
from omni_flow.examples.longcat_next.role_impl.sglang_backend_next_request import (
    NextRequestParser,
)


def _encode_replay_token(payload: dict) -> str:
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return "omni_replay_v1:" + base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


@pytest.fixture
def next_parser():
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    backend = Tokenizer(models.BPE({value: idx for idx, value in enumerate(alphabet)}, []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    source = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        chat_template="checkpoint template intentionally differs",
        additional_special_tokens=[
            "<longcat_img_start>",
            "<longcat_audiogen_start>",
            "<longcat_img_pad>",
            "<longcat_audio_pad>",
        ],
    )
    parser = NextRequestParser(
        SimpleNamespace(max_running_requests=4, config={}),
        {},
        tokenizer=source,
        model_config={},
    )
    initialize_preprocessing(parser)
    try:
        yield parser, source
    finally:
        parser.close()


@pytest.mark.parametrize("wire_format", ["replay_part", "omni_event", "media_attached", "top_level"])
def test_replay_token_envelope_and_request_splice_preserves_hashes_and_offsets(next_parser, wire_format):
    parser, source = next_parser
    img_pad_id = source.convert_tokens_to_ids("<longcat_img_pad>")
    img_start_id = source.convert_tokens_to_ids("<longcat_img_start>")
    prefix_ids = [img_start_id]
    gen_tokens = [img_pad_id, img_pad_id, 42]
    codebooks = [
        [11, 22, 33, 44, 55, 66, 77, 88],
        [9, 8, 7, 6, 5, 4, 3, 2],
        [0, 0, 0, 0, 0, 0, 0, 0],
    ]
    controls = [[1, 0], [1, 0], [0, 0]]
    token = _encode_replay_token(
        {
            "version": 1,
            "modality": "image",
            "prefix_token_ids": prefix_ids,
            "token_ids": gen_tokens,
            "codebook_rows": codebooks,
            "control_rows": controls,
        }
    )

    if wire_format == "replay_part":
        assistant_msg = {
            "role": "assistant",
            "content": [{"type": "replay_token", "replay_token": token}],
        }
    elif wire_format == "omni_event":
        assistant_msg = {
            "role": "assistant",
            "content": [{"type": "omni_event", "name": "replay_token", "data": token}],
        }
    elif wire_format == "media_attached":
        assistant_msg = {
            "role": "assistant",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,AA=="},
                    "replay_token": token,
                }
            ],
        }
    else:
        assistant_msg = {"role": "assistant", "content": "", "replay_token": token}

    payload = {
        "model": "longcat-next-chat",
        "messages": [
            {"role": "user", "content": "Draw a cat"},
            assistant_msg,
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
                    {"type": "text", "text": "Compare both images"},
                ],
            },
        ],
    }
    envelope = build_openai_envelope(payload)
    request = envelope["input_params"]["input_request"]
    name, config = parser.native_graph_config()
    frames = asyncio.run(
        transform(
            native().RustImplementation(name.replace("parse_request", "prepare_request"), config),
            {"input_request": request},
        )
    )

    # Only the external user image should emit an encoder frame; replay <longcat_img_pad> must NOT.
    image_frames = [frame for frame in frames if "image" in frame]
    assert len(image_frames) == 1
    final_frame = frames[-1]
    full_ids = final_frame["full_text_ids"]
    extra = json.loads(final_frame["input_extra_infos"])

    segments = extra["longcat_replay_segments"]
    assert len(segments) == 1
    seg_offset = segments[0]["offset"]
    spliced_len = len(prefix_ids) + len(gen_tokens)
    assert full_ids[seg_offset : seg_offset + spliced_len] == prefix_ids + gen_tokens

    # Subsequent external image modality_offset must point to its shifted <longcat_img_pad> token.
    img_offset = image_frames[0]["modality_offset"]
    assert img_offset >= seg_offset + spliced_len
    assert full_ids[img_offset] == img_pad_id

    # Hash overrides must match LongCat-Next sample()'s hash_audio_code_rows bit-for-bit.
    overrides = extra["omni_input_hash_overrides"]
    assert len(overrides) == 1
    assert overrides[0]["offset"] == seg_offset
    expected_gen_hashes = (
        hash_audio_code_rows(
            torch.tensor(gen_tokens, dtype=torch.int64),
            torch.cat(
                (
                    torch.tensor(codebooks, dtype=torch.int64),
                    torch.tensor(controls, dtype=torch.int64),
                ),
                dim=-1,
            ),
        )
        .reshape(-1)
        .tolist()
    )
    assert overrides[0]["hash_ids"] == prefix_ids + expected_gen_hashes


def test_apply_replay_segments_matches_live_projection_and_skips_hot_kv_prefix():
    class _StubProcessor:
        def __init__(self):
            self.visual_calls = 0
            self.audio_calls = 0

        def get_visual_embed_given_tokens(self, text_ids, text_embeds, multi_ids):
            self.visual_calls += 1
            return text_embeds + multi_ids.to(text_embeds.dtype)[:, : text_embeds.shape[-1]] * 0.25 + text_ids.to(text_embeds.dtype).unsqueeze(-1)

        def get_audio_embeddings(self, text_ids, multi_ids, text_embeds, ext_ids):
            self.audio_calls += 1
            return (
                text_embeds
                + multi_ids.to(text_embeds.dtype)[:, : text_embeds.shape[-1]] * 0.5
                + ext_ids.to(text_embeds.dtype).unsqueeze(-1) * 10.0
            )

    processor = _StubProcessor()
    model = object.__new__(LongcatNextForCausalLM)
    model.sampler = SimpleNamespace(input_processor=processor)

    codebooks = [
        [1, 2, 3, 4, 5, 6, 7, 8],
        [2, 3, 4, 5, 6, 7, 8, 9],
        [3, 4, 5, 6, 7, 8, 9, 10],
    ]
    controls = [[1, 0], [2, 3], [0, 0]]
    segment = {
        "offset": 2,
        "segment": {
            "version": 1,
            "modality": "image",
            "prefix_token_ids": [100],
            "token_ids": [201, 202, 203],
            "codebook_rows": codebooks,
            "control_rows": controls,
        },
    }

    # Case 1: Cold recompute (prefix_len = 0, extend_len = 7); gen rows live at indices [3, 4, 5].
    input_ids = torch.tensor([10, 11, 100, 201, 202, 203, 12], dtype=torch.int64)
    base_embeds = torch.arange(7 * 4, dtype=torch.float32).reshape(7, 4)
    req = SimpleNamespace(input_extra_infos={"longcat_replay_segments": [segment]})
    batch_cold = SimpleNamespace(
        reqs=[req],
        extend_prefix_lens_cpu=[0],
        extend_seq_lens_cpu=[7],
    )
    rebuilt = model._apply_replay_segments(input_ids, base_embeds, batch_cold)
    assert processor.visual_calls == 1
    assert processor.audio_calls == 1

    expected = base_embeds.clone()
    expected[3:4] = processor.get_visual_embed_given_tokens(
        input_ids[3:4],
        base_embeds[3:4],
        torch.tensor([codebooks[0]], dtype=torch.int64),
    )
    expected[4:5] = processor.get_audio_embeddings(
        input_ids[4:5],
        torch.tensor([codebooks[1]], dtype=torch.int64),
        base_embeds[4:5],
        torch.tensor([3], dtype=torch.int64),
    )
    # Mode 0 (index 5) and non-replay indices stay untouched.
    torch.testing.assert_close(rebuilt, expected, rtol=0.0, atol=0.0)

    # Case 2: Hot KV hit covering entire replay segment (prefix_len = 6 >= gen_end = 6) -> zero calls.
    processor.visual_calls = 0
    processor.audio_calls = 0
    batch_hot = SimpleNamespace(
        reqs=[req],
        extend_prefix_lens_cpu=[6],
        extend_seq_lens_cpu=[1],
    )
    hot_embeds = base_embeds[6:7].clone()
    out_hot = model._apply_replay_segments(input_ids[6:7], hot_embeds, batch_hot)
    assert processor.visual_calls == 0
    assert processor.audio_calls == 0
    assert out_hot is hot_embeds


def test_longcat_next_sample_emits_embedding_controls_matching_hash():
    text_ids = torch.tensor([201, 202], dtype=torch.int64)
    multi_tokens = torch.tensor(
        [[1, 2, 3, 4, 5, 6, 7, 8], [8, 7, 6, 5, 4, 3, 2, 1]],
        dtype=torch.int64,
    )
    controls = torch.tensor([[1, 0], [2, 5]], dtype=torch.int64)
    embedding = torch.randn(2, 4)

    class _Sampler:
        def sample(self, *_args):
            return text_ids, {
                "output_multi_ids": multi_tokens,
                "input_embedding": embedding,
                "embedding_controls": controls,
            }

    model = object.__new__(LongcatNextForCausalLM)
    model.sampler = _Sampler()
    _, outputs = model.sample(SimpleNamespace(), None, None)
    assert "embedding_controls" in outputs
    torch.testing.assert_close(outputs["embedding_controls"], controls)
    expected_hashes = hash_audio_code_rows(
        text_ids, torch.cat((multi_tokens, controls), dim=-1)
    )
    torch.testing.assert_close(outputs[SEQUENCE_INPUT_HASH_IDS_KEY], expected_hashes)
