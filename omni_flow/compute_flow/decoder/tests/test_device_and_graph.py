from types import SimpleNamespace

import pytest
import torch

from omni_flow.compute_flow.utils.device import (
    DeviceBackend,
    get_device_backend,
    register_device_backend,
)
from omni_flow.compute_flow.decoder.graph import (
    DecoderGraphBucket,
    DecoderNPUGraphRunner,
    EagerDecoderGraphRunner,
    StaticDecoderGraphRunner,
    create_decoder_graph_runner,
)
from omni_flow.compute_flow.utils.modeling import (
    PackedSequenceMetadata,
    materialize_packed_sequence_metadata,
)


def test_custom_compute_device_backend_is_shared_and_registerable():
    @register_device_backend("test_accelerator")
    class TestBackend(DeviceBackend):
        device_type = "test_accelerator"

        def is_available(self):
            return True

        def current_device(self):
            return torch.device("cpu")

        def activate(self, device):
            self.activated = device

    assert isinstance(get_device_backend("test_accelerator"), TestBackend)


def test_unregistered_device_graph_uses_eager_fallback():
    runner = create_decoder_graph_runner(
        SimpleNamespace(type="test_accelerator"), enabled=True
    )
    assert isinstance(runner, EagerDecoderGraphRunner)
    result = runner.run(
        "bucket", {"x": torch.tensor([1])}, lambda values: values["x"] + 1
    )
    assert result.item() == 2


def test_npu_graph_runner_is_available_without_eager_torch_npu_import():
    runner = create_decoder_graph_runner(
        SimpleNamespace(type="npu"), enabled=True, warmup_steps=1
    )
    # pytest may collect the migrated package through a second import alias;
    # compare the stable implementation identity instead of class object id.
    assert type(runner).__name__ == DecoderNPUGraphRunner.__name__
    # No tensor batch means the runner takes its portable eager path; importing
    # torch_npu is deferred until a real NPU capture is requested.
    assert runner.run("bucket", {}, lambda values: len(values)) == 0


def test_static_decoder_runner_is_shared_by_decoder_families():
    runner = StaticDecoderGraphRunner(
        "cpu", enabled=True, graph_runner=EagerDecoderGraphRunner()
    )
    audio = DecoderGraphBucket("qwen3_omni", "audio_codec", 1, variant=50)
    depth = DecoderGraphBucket("personaplex", "depformer", 1)
    inputs = {"x": torch.tensor([2])}

    assert runner.run(audio, inputs, lambda values: values["x"] + 1).item() == 3
    assert runner.run(depth, inputs, lambda values: values["x"] + 2).item() == 4
    assert audio != depth


def test_static_decoder_runner_binds_bucket_owned_packed_metadata():
    runner = StaticDecoderGraphRunner(
        "cpu", enabled=True, graph_runner=EagerDecoderGraphRunner()
    )
    bucket = DecoderGraphBucket("test", "packed_attention", 2)
    inputs = runner.prepare_packed_sequence_inputs(
        bucket,
        {"x": torch.arange(5)},
        (2, 3),
    )

    def forward(values):
        metadata = materialize_packed_sequence_metadata(
            (2, 3), token_count=5, device=values["x"].device
        )
        assert metadata.starts is values[PackedSequenceMetadata.STARTS_KEY]
        assert metadata.lengths is values[PackedSequenceMetadata.LENGTHS_KEY]
        assert metadata.cu_seqlens is values[
            PackedSequenceMetadata.CU_SEQLENS_KEY
        ]
        return values["x"] + metadata.token_count

    torch.testing.assert_close(
        runner.run(bucket, inputs, forward), torch.arange(5) + 5
    )

    replay_inputs = runner.prepare_packed_sequence_inputs(
        bucket,
        {"x": torch.arange(5) * 2},
        (2, 3),
    )
    assert (
        replay_inputs[PackedSequenceMetadata.CU_SEQLENS_KEY]
        is inputs[PackedSequenceMetadata.CU_SEQLENS_KEY]
    )


def test_static_decoder_runner_rejects_layout_change_for_one_bucket():
    runner = StaticDecoderGraphRunner(
        "cpu", enabled=True, graph_runner=EagerDecoderGraphRunner()
    )
    bucket = DecoderGraphBucket("test", "packed_attention", 2)
    runner.prepare_packed_sequence_inputs(
        bucket,
        {"x": torch.arange(5)},
        (2, 3),
    )

    with pytest.raises(ValueError, match="already owns packed layout"):
        runner.prepare_packed_sequence_inputs(
            bucket,
            {"x": torch.arange(5)},
            (1, 4),
        )
