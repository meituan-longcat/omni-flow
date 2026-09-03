from __future__ import annotations

import torch

from omni_flow.compute_flow.encoder.audio_encoder.base import (
    AudioEncoderBatch,
    AudioEncoderHook,
    AudioEncoderResult,
    pad_last_dim,
)
from omni_flow.compute_flow.encoder.cuda_graph import EncoderCUDAGraphRunner


def test_pad_last_dim_preserves_values_and_rounds_bucket():
    left = torch.tensor([[1.0, 2.0, 3.0]])
    right = torch.tensor([[4.0, 5.0, 6.0, 7.0, 8.0]])
    padded, lengths = pad_last_dim([left, right], multiple=4)
    assert padded.shape == (2, 1, 8)
    assert lengths.tolist() == [3, 5]
    torch.testing.assert_close(padded[0, 0, :3], left[0])
    torch.testing.assert_close(padded[1, 0, :5], right[0])


def test_cuda_graph_runner_cpu_falls_back_once():
    runner = EncoderCUDAGraphRunner(enabled=True)
    calls = []

    def forward(inputs):
        calls.append(1)
        return inputs["x"] + 1

    output = runner.run((1, 2), {"x": torch.zeros(1, 2)}, forward)
    assert calls == [1]
    torch.testing.assert_close(output, torch.ones(1, 2))


class _FakeHook(AudioEncoderHook):
    model_family = "fake"

    def __init__(self):
        super().__init__("fake", device=torch.device("cpu"), dtype=torch.float32)
        self.forward_calls = 0

    def prepare(self, payload, options):
        return torch.arange(int(payload), dtype=torch.float32).view(1, -1)

    def collate(self, prepared):
        values, lengths = pad_last_dim(prepared)
        return AudioEncoderBatch({"values": values}, lengths)

    def forward(self, batch):
        self.forward_calls += 1
        return batch.tensors["values"].transpose(1, 2)

    def split(self, output, batch):
        return [
            AudioEncoderResult(output[i, : int(length)], int(length))
            for i, length in enumerate(batch.lengths)
        ]


def test_hook_contract_does_one_forward_for_mixed_lengths():
    hook = _FakeHook()
    prepared = [hook.prepare(value, {}) for value in (3, 5, 2)]
    batch = hook.collate(prepared)
    results = hook.split(hook.forward(batch), batch)
    assert hook.forward_calls == 1
    assert [result.token_count for result in results] == [3, 5, 2]
    assert [tuple(result.embedding.shape) for result in results] == [
        (3, 1),
        (5, 1),
        (2, 1),
    ]
