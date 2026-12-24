"""Contract tests for LongcatNext's model-specific encoder hooks."""

from pathlib import Path

import torch
import yaml

from omni_flow.compute_flow.encoder.audio_encoder.base import AudioEncoderHook
from omni_flow.compute_flow.encoder.output import declared_output_device
from omni_flow.compute_flow.encoder.vision_encoder.base import VisionEncoderHook
from omni_flow.examples.longcat_next.role_impl.audio_encoder import (
    LongcatNextAudioEncoderHook,
    _PreparedAudio,
)
from omni_flow.examples.longcat_next.role_impl.vision_encoder import (
    LongcatNextVisionEncoderHook,
    _PreparedImage,
)


def test_hooks_use_common_compute_flow_contracts():
    assert issubclass(LongcatNextAudioEncoderHook, AudioEncoderHook)
    assert issubclass(LongcatNextVisionEncoderHook, VisionEncoderHook)


def test_resource_provisions_hbm_for_declared_vision_outputs():
    resource = yaml.safe_load(
        (Path(__file__).parents[1] / "resource.yaml").read_text(encoding="utf-8")
    )
    group = resource["resources"]["resource_groups"][0]
    assert "hbm_capacity_gb" not in group["memory_manager"]
    assert group["memory_manager"]["cpu_capacity_gb"] > 0


def test_vision_collate_and_split_preserve_request_boundaries():
    hook = object.__new__(LongcatNextVisionEncoderHook)
    hook.device = torch.device("cpu")
    hook.dtype = torch.bfloat16
    batch = hook.collate(
        [
            _PreparedImage(torch.ones(2, 3, dtype=torch.float64), 2, [[1, 1, 2]]),
            _PreparedImage(torch.ones(3, 3, dtype=torch.float64), 3, [[1, 1, 3]]),
        ]
    )

    assert batch.tensors["image_pixels"].shape == (5, 3)
    assert batch.tensors["image_pixels"].dtype == torch.bfloat16
    assert batch.metadata["image_grid"] == [[1, 1, 2], [1, 1, 3]]
    results = hook.split(torch.arange(20).reshape(5, 4), batch)
    assert [result.token_count for result in results] == [2, 3]
    assert [tuple(result.embedding.shape) for result in results] == [(2, 4), (3, 4)]
    assert [declared_output_device(result.embedding) for result in results] == [
        "cpu",
        "cpu",
    ]


def test_audio_collate_pads_segments_and_split_uses_bridge_lengths():
    hook = object.__new__(LongcatNextAudioEncoderHook)
    hook.device = torch.device("cpu")
    batch = hook.collate(
        [
            _PreparedAudio(torch.ones(1, 4, 3), [4], [2]),
            _PreparedAudio(torch.ones(2, 6, 3), [6, 5], [3, 1]),
        ]
    )

    assert batch.tensors["audio_pixels"].shape == (3, 6, 3)
    assert batch.tensors["encoder_lengths"].tolist() == [4, 6, 5]
    assert batch.tensors["bridge_lengths"].tolist() == [2, 3, 1]
    assert batch.lengths.tolist() == [2, 4]
    results = hook.split(torch.arange(24).reshape(6, 4), batch)
    assert [result.token_count for result in results] == [2, 4]
    assert [tuple(result.embedding.shape) for result in results] == [(2, 4), (4, 4)]


def test_audio_prepare_consumes_preloaded_bytes_and_removes_scratch(monkeypatch):
    from omni_flow.examples.longcat_next.encoder import audio_encoder_helper
    hook = object.__new__(LongcatNextAudioEncoderHook)
    hook.audio_processor = object()
    hook.hf_config = object()
    paths = []

    def preprocess(path, processor, config):
        assert processor is hook.audio_processor and config is hook.hf_config
        assert Path(path).read_bytes() == b"already-read-native-media"
        paths.append(Path(path))
        return torch.ones(1, 4, 3), [4], [2]

    monkeypatch.setattr(audio_encoder_helper, "preprocess_audio_from_path", preprocess)
    result = hook.prepare(b"already-read-native-media", {})
    assert hook.media_payload_type == "bytes"
    assert result.encoder_lengths == [4]
    assert len(paths) == 1 and not paths[0].exists()
