import torch

from omni_flow.compute_flow.encoder.output import declared_output_device
from omni_flow.compute_flow.encoder.vision_encoder.base import VisionEncoderBatch
from omni_flow.examples.minicpmo_4_5.role_impl.encoders import (
    MiniCPMO45VisionEncoderHook,
)


def test_vision_embeddings_use_the_encoder_device_pool():
    hook = object.__new__(MiniCPMO45VisionEncoderHook)
    hook.device = torch.device("cuda:0")
    batch = VisionEncoderBatch(
        tensors={},
        token_lengths=torch.tensor([2, 1]),
    )

    results = hook.split(torch.zeros(3, 4), batch)

    assert [result.token_count for result in results] == [2, 1]
    assert [declared_output_device(result.embedding) for result in results] == [
        "cuda:0",
        "cuda:0",
    ]
