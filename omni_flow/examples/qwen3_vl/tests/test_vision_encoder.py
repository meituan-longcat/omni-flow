import pytest
import torch
from types import SimpleNamespace

import omni_flow.examples.qwen3_vl.role_impl.vision_encoder as vision_module
from omni_flow.compute_flow.encoder.vision_encoder.base import (
    VisionEncoderResult,
    split_by_lengths,
)
from omni_flow.examples.qwen3_vl.role_impl.vision_encoder import (
    Qwen3VLVisionEncoderHook,
    merged_token_lengths,
    split_main_and_deepstack,
)
from omni_flow.compute_flow.encoder.vision_encoder.video_io import (
    SGLangQwenVideoPreprocessor,
)
from omni_flow.examples.qwen3_vl.role_impl.qwen3_vl_vision import (
    Qwen3VLVisionAttention,
)
from omni_flow.compute_flow.encoder.vision_encoder.role import BatchedVisionEncoderRole


def test_qwen3_vl_merged_lengths_support_packed_batch():
    grid = torch.tensor([[1, 28, 28], [2, 14, 20]], dtype=torch.int32)
    assert merged_token_lengths(grid, 2).tolist() == [196, 140]


def test_qwen3_vl_split_preserves_main_and_deepstack_order():
    packed = torch.arange(5 * 16, dtype=torch.float32).reshape(5, 16)
    main, deep = split_main_and_deepstack(
        packed, hidden_size=4, deepstack_count=3
    )
    assert torch.equal(main, packed[:, :4])
    assert torch.equal(deep, packed[:, 4:])
    assert [part.shape[0] for part in split_by_lengths(main, [2, 3])] == [2, 3]


def test_packed_split_rejects_stale_lengths():
    with pytest.raises(ValueError, match="lengths sum"):
        split_by_lengths(torch.zeros(4, 2), [1, 2])


def test_qwen3_vl_grid_must_match_spatial_merger():
    with pytest.raises(ValueError, match="divisible"):
        merged_token_lengths(torch.tensor([[1, 3, 3]]), 2)


def test_dynamic_batch_video_unwrap_preserves_frame_list():
    frames = [object(), object()]
    payload, modality = BatchedVisionEncoderRole._unwrap_payload(
        {"video": [frames]}
    )
    assert payload is frames
    assert modality == "video"


def test_video_prepare_samples_during_decode_and_preserves_metadata(tmp_path):
    video = tmp_path / "motion.mp4"
    video.write_bytes(b"video fixture")
    calls = []
    metadata = SimpleNamespace(fps=30.0, frames_indices=[0, 15, 30, 45])

    class Processor:
        video_token = "<|video_pad|>"

        def __call__(self, **kwargs):
            calls.append(kwargs)
            return {
                "pixel_values_videos": torch.zeros(4, 3),
                "video_grid_thw": torch.tensor([[1, 2, 2]]),
                "input_ids": torch.tensor([[10, 11, 12, 13, 14]]),
            }

    hook = object.__new__(Qwen3VLVisionEncoderHook)
    hook.processor = Processor()
    decoded = torch.zeros(4, 3, 8, 8)
    video_call = {}

    class VideoPreprocessor:
        def process(self, processor, payload, options, *, device=None):
            video_call.update(payload=payload, options=options, device=device)
            return processor(
                text=[processor.video_token],
                videos=[decoded],
                video_metadata=[metadata],
                do_sample_frames=False,
                return_tensors="pt",
            )

    hook.video_preprocessor = VideoPreprocessor()
    prepared = hook.prepare(
        str(video), {"modality": "video", "fps": [2.0], "max_pixels": [1024]}
    )

    assert len(calls) == 1
    assert video_call == {
        "payload": str(video),
        "options": {"fps": 2.0, "max_pixels": 1024},
        "device": torch.device("cpu"),
    }
    assert calls[0]["videos"][0] is decoded
    assert calls[0]["video_metadata"] == [metadata]
    assert calls[0]["do_sample_frames"] is False
    assert "max_pixels" not in calls[0]
    assert "fps" not in calls[0]
    assert prepared.modality == "video"
    assert prepared.grid_thw.tolist() == [[1, 2, 2]]
    assert prepared.token_ids.tolist() == [10, 11, 12, 13, 14]


def test_sglang_video_preprocessor_closes_decoder_and_forwards_options():
    seen = {}
    metadata = object()

    class Decoder:
        def __init__(self, filename, *, device):
            seen["filename"] = filename
            seen["device"] = device

        def __enter__(self):
            return self

        def __exit__(self, *args):
            seen["closed"] = True

    async def fake_preprocess_video(decoder, *, video_config):
        seen["decoder"] = decoder
        seen["video_config"] = video_config
        return "decoded", metadata

    adapter = SGLangQwenVideoPreprocessor(
        decoder_type=Decoder,
        preprocess=fake_preprocess_video,
        backend="decord",
    )
    decoded, returned_metadata = adapter.decode(
        "/video.mp4",
        {"nframes": 8, "max_pixels": 1024},
    )

    assert decoded == "decoded"
    assert returned_metadata is metadata
    assert seen["filename"] == "/video.mp4"
    assert seen["device"] == "cpu"
    assert seen["decoder"].__class__ is Decoder
    assert seen["video_config"] == {
        "nframes": 8,
        "max_pixels": 1024,
    }
    assert seen["closed"] is True


def test_wrap_result_keeps_metadata_local_to_vision_hook():
    captured = {}

    class MemoryManager:
        @staticmethod
        def has_local_tmp_pool(_device):
            return True

        def create_outputs(self, specs):
            return [torch.empty(spec["shape"], dtype=spec["dtype"]) for spec in specs]

        def wrap_output_for_return(self, frame):
            captured.update(frame)
            return frame

    role = object.__new__(BatchedVisionEncoderRole)
    role.output_name = "image_emb"
    role.memory_manager = MemoryManager()
    meta = SimpleNamespace(gc_id="request-1", session_id="session-1")
    result = VisionEncoderResult(
        embedding=torch.ones(2, 4),
        token_count=2,
        auxiliary={"input_deepstack_embeds": torch.ones(2, 12)},
        metadata={
            "modality": "image",
            "grid_thw": [1, 4, 4],
            "cuda_graph_enabled": True,
        },
    )

    returned = role._wrap_result(meta, result)

    assert set(returned) == {"image_emb", "input_deepstack_embeds"}
    assert "vision_encoder_info" not in captured
    assert torch.equal(returned["image_emb"], result.embedding)


def test_processor_options_unwrap_graph_singletons():
    assert Qwen3VLVisionEncoderHook._processor_options({
        "fps": [2.0],
        "nframes": [8],
        "max_frames": [16],
        "unrelated": [1],
    }) == {"fps": 2.0, "nframes": 8, "max_frames": 16}


def test_image_prepare_supplies_qwen_image_placeholder(monkeypatch):
    calls = {}

    class Processor:
        image_token = "<|image_pad|>"

        def __call__(self, **kwargs):
            calls.update(kwargs)
            return {
                "pixel_values": torch.zeros(4, 3),
                "image_grid_thw": torch.tensor([[1, 2, 2]]),
            }

    hook = object.__new__(Qwen3VLVisionEncoderHook)
    hook.processor = Processor()
    monkeypatch.setattr(vision_module, "load_image", lambda payload: payload)

    prepared = hook.prepare(object(), {"modality": "image"})

    assert calls["text"] == ["<|image_pad|>"]
    assert calls["device"] == torch.device("cpu")
    assert prepared.modality == "image"
    assert prepared.grid_thw.tolist() == [[1, 2, 2]]


def test_qwen_declares_processor_accelerator_support():
    assert Qwen3VLVisionEncoderHook.supported_processor_accelerators == ("cuda",)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_image_prepare_keeps_accelerator_pixels_resident(monkeypatch):
    calls = {}
    pixels = torch.zeros(4, 3, device="cuda")

    class Processor:
        image_token = "<|image_pad|>"

        def __call__(self, **kwargs):
            calls.update(kwargs)
            return {
                "pixel_values": pixels,
                "image_grid_thw": torch.tensor([[1, 2, 2]]),
            }

    hook = object.__new__(Qwen3VLVisionEncoderHook)
    hook.processor = Processor()
    hook.processor_device = torch.device("cuda:0")
    monkeypatch.setattr(vision_module, "load_image", lambda payload: payload)

    prepared = hook.prepare(object(), {"modality": "image"})

    assert calls["device"] == torch.device("cuda:0")
    assert prepared.pixel_values.device.type == "cuda"
    assert prepared.pixel_values.data_ptr() == pixels.data_ptr()
    assert prepared.grid_thw.device.type == "cpu"


def test_collate_builds_device_graph_inputs_and_keeps_grid_as_metadata():
    seen = {}

    class Visual:
        def position_inputs(self, grid):
            seen["grid_device"] = grid.device.type
            return (
                torch.zeros(4, 8, device="meta"),
                torch.zeros(4, 4, device="meta"),
                torch.zeros(4, 4, device="meta"),
                (4,),
            )

        def embed_patches(self, pixels, position_embeddings):
            return position_embeddings

        def forward_encoded(self, hidden_states, _cos, _sin, sequence_metadata):
            seen["forward_metadata"] = sequence_metadata
            return hidden_states

    hook = object.__new__(Qwen3VLVisionEncoderHook)
    hook.device = torch.device("meta")
    hook.dtype = torch.float16
    hook.spatial_merge_size = 2
    hook.visual = Visual()
    prepared = [
        vision_module._PreparedQwen3VLItem(
            pixel_values=torch.zeros(4, 3),
            grid_thw=torch.tensor([[1, 2, 2]], dtype=torch.int32),
            modality="image",
        )
    ]

    batch = hook.collate(prepared)

    assert set(batch.tensors) == {
        "hidden_states",
        "rotary_cos",
        "rotary_sin",
        "__packed_sequence_starts",
        "__packed_sequence_lengths",
        "__packed_sequence_cu_seqlens",
    }
    assert all(tensor.device.type == "meta" for tensor in batch.tensors.values())
    assert seen["grid_device"] == "cpu"
    assert batch.metadata["grid_thw_cpu"].device.type == "cpu"
    assert batch.metadata["sequence_lengths"] == (4,)
    assert batch.token_lengths.tolist() == [1]

    hook._active_sequence_lengths = (4,)
    hook.graph_forward(batch.tensors)
    graph_metadata = seen["forward_metadata"]
    assert graph_metadata.sequence_lengths == (4,)
    assert graph_metadata.starts is batch.tensors["__packed_sequence_starts"]
    assert graph_metadata.lengths is batch.tensors["__packed_sequence_lengths"]
    assert graph_metadata.cu_seqlens is batch.tensors[
        "__packed_sequence_cu_seqlens"
    ]


def test_qwen3_vl_attention_uses_common_packed_backend():
    config = SimpleNamespace(hidden_size=16, num_heads=4)
    attention = Qwen3VLVisionAttention(
        config,
        device=torch.device("cpu"),
        dtype=torch.float32,
        attention_backend="sdpa",
    )
    hidden = torch.randn(5, 16)
    cos = torch.ones(5, 4)
    sin = torch.zeros(5, 4)
    output = attention(hidden, cos, sin, (2, 3))
    assert output.shape == hidden.shape
    assert attention.attention.backend_name == "sdpa"
