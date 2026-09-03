"""CPU-only tests for the shared audio encoder contracts and execution path."""

from __future__ import annotations

import asyncio
import unittest
from types import SimpleNamespace

import torch

from omni_flow.compute_flow.utils.device import DeviceAdapter

from .base import (
    AudioEncoderBatch,
    AudioEncoderHook,
    AudioEncoderResult,
    AudioReferenceArtifact,
    pad_last_dim,
)
from ..cuda_graph import EncoderCUDAGraphRunner
from .registry import create_audio_encoder_hook, register_audio_encoder_hook
from .role import BatchedAudioEncoderRole


class _CPUHook(AudioEncoderHook):
    model_family = "audio-encoder-test-cpu"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.forward_calls = 0

    def prepare(self, payload, options):
        del options
        return torch.as_tensor(payload, dtype=torch.float32)

    def collate(self, prepared):
        tensors, lengths = pad_last_dim(prepared)
        return AudioEncoderBatch(tensors={"audio": tensors}, lengths=lengths)

    def forward(self, batch):
        self.forward_calls += 1
        return batch.tensors["audio"] + 1

    def split(self, output, batch):
        return [
            AudioEncoderResult(output[index, :length], int(length))
            for index, length in enumerate(batch.lengths.tolist())
        ]


class _KeyedCPUHook(_CPUHook):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.batch_sizes = []

    def batch_key(self, prepared):
        return int(prepared.numel())

    def forward(self, batch):
        self.batch_sizes.append(batch.size)
        return super().forward(batch)


class _FakeMemoryManager:
    def __init__(self):
        self.frames = []

    def create_output(self, name, **kwargs):
        del name
        return torch.empty(kwargs["shape"], dtype=kwargs["dtype"])

    def get_real_tensor(self, wrapped):
        return wrapped

    def wrap_output_for_return(self, frame):
        self.frames.append(dict(frame))
        return frame


class TestAudioReferenceArtifact(unittest.TestCase):
    def test_encoder_result_positional_contract_is_unchanged(self):
        embedding = torch.ones(2, 3)
        result = AudioEncoderResult(embedding, 2, {"source": "asr"})
        self.assertIs(result.embedding, embedding)
        self.assertEqual(result.token_count, 2)
        self.assertEqual(result.metadata, {"source": "asr"})
        self.assertIsNone(result.reference_artifact)

    def test_codec_only_artifact_detaches_and_describes_tensors(self):
        source = torch.arange(6, dtype=torch.int32).reshape(2, 3).transpose(0, 1)
        artifact = AudioReferenceArtifact(
            tensors={"audio_codes": source},
            kind="codec_prompt",
            token_count=3,
            frame_count=3,
            cache_key="fish-s2:abc",
            reference_hash="sha256:abc",
            model_revision="r1",
            metadata={"sample_rate": 24000},
        ).detach_cpu()

        self.assertTrue(artifact.tensors["audio_codes"].is_contiguous())
        self.assertEqual(
            artifact.info(),
            {
                "schema_version": 1,
                "kind": "codec_prompt",
                "token_count": 3,
                "tensor_names": ["audio_codes"],
                "cache_key": "fish-s2:abc",
                "frame_count": 3,
                "reference_hash": "sha256:abc",
                "model_revision": "r1",
                "metadata": {"sample_rate": 24000},
            },
        )

    def test_artifact_rejects_invalid_tensors_and_reserved_names(self):
        with self.assertRaises(TypeError):
            AudioReferenceArtifact(tensors={"audio_codes": [1, 2, 3]})
        with self.assertRaises(ValueError):
            AudioReferenceArtifact(tensors={"audio_reference_info": torch.ones(1)})
        with self.assertRaises(ValueError):
            AudioReferenceArtifact(
                tensors={"audio_codes": torch.ones(1)}, frame_count=-1
            )

    def test_embedding_result_can_also_carry_reference(self):
        artifact = AudioReferenceArtifact(tensors={"speaker_embedding": torch.ones(4)})
        result = AudioEncoderResult(torch.ones(2, 4), 2, reference_artifact=artifact)
        self.assertIs(result.reference_artifact, artifact)


class TestBatchingAndExecution(unittest.TestCase):
    def test_pad_last_dim_preserves_lengths_and_rounds_bucket(self):
        padded, lengths = pad_last_dim(
            [torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0, 5.0])],
            multiple=4,
        )
        self.assertEqual(tuple(padded.shape), (2, 4))
        self.assertEqual(lengths.tolist(), [2, 3])
        self.assertEqual(padded[1].tolist(), [3.0, 4.0, 5.0, 0.0])

    def test_eager_batch_calls_model_forward_once(self):
        role = BatchedAudioEncoderRole.__new__(BatchedAudioEncoderRole)
        role.device = torch.device("cpu")
        role.device_adapter = DeviceAdapter(role.device)
        role.hook = _CPUHook("unused", device=torch.device("cpu"), dtype=torch.float32)
        role.cuda_graph = EncoderCUDAGraphRunner(enabled=False)

        results = role._run_hook_batch([([1.0, 2.0], {}), ([3.0], {})])

        self.assertEqual(role.hook.forward_calls, 1)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].embedding.tolist(), [2.0, 3.0])

    def test_stateful_hook_partitions_incompatible_members_and_restores_order(self):
        role = BatchedAudioEncoderRole.__new__(BatchedAudioEncoderRole)
        role.device = torch.device("cpu")
        role.device_adapter = DeviceAdapter(role.device)
        role.hook = _KeyedCPUHook(
            "unused", device=torch.device("cpu"), dtype=torch.float32
        )
        role.cuda_graph = EncoderCUDAGraphRunner(enabled=False)

        results = role._run_hook_batch(
            [([1.0], {}), ([2.0, 3.0], {}), ([4.0], {})]
        )

        self.assertEqual(role.hook.batch_sizes, [2, 1])
        self.assertEqual([result.embedding.tolist() for result in results], [
            [2.0],
            [3.0, 4.0],
            [5.0],
        ])

    def test_reference_tensors_are_published_under_declared_names(self):
        role = BatchedAudioEncoderRole.__new__(BatchedAudioEncoderRole)
        role.memory_manager = _FakeMemoryManager()
        frame = {}
        artifact = AudioReferenceArtifact(
            tensors={"audio_codes": torch.tensor([[1, 2]], dtype=torch.int32)},
            kind="codec_prompt",
        )

        role._publish_reference(
            artifact, SimpleNamespace(gc_id="r1", session_id="s1"), frame
        )

        self.assertTrue(
            torch.equal(frame["audio_codes"], artifact.tensors["audio_codes"])
        )
        self.assertNotIn("audio_reference_info", frame)

    def test_encode_does_not_publish_implicit_info_fields(self):
        role = BatchedAudioEncoderRole.__new__(BatchedAudioEncoderRole)
        role.memory_manager = _FakeMemoryManager()
        role.output_name = "audio_emb"
        role.hook = SimpleNamespace(model_family="test")
        role.cuda_graph = SimpleNamespace(captured_keys=())
        role._forward_executor = None
        reference = AudioReferenceArtifact(
            tensors={"speaker_embedding": torch.ones(4)},
            kind="speaker_prompt",
            metadata={"sample_rate": 16000},
        )
        role._run_hook_batch = lambda _items: [
            AudioEncoderResult(
                embedding=torch.ones(2, 4),
                token_count=2,
                metadata={"acoustic_token_count": 2},
                reference_artifact=reference,
            )
        ]
        meta = SimpleNamespace(gc_id="r1", session_id="s1")

        output = asyncio.run(
            role.encode(
                {"dispatch-1": (meta, {"audio": [torch.ones(8)]})},
                "batch-rid",
            )
        )

        self.assertEqual(set(output["dispatch-1"]), {"audio_emb", "speaker_embedding"})
        self.assertNotIn("audio_encoder_info", role.memory_manager.frames[0])
        self.assertNotIn("audio_reference_info", role.memory_manager.frames[0])


class TestRegistry(unittest.TestCase):
    def test_explicit_class_path_constructs_without_builtin_imports(self):
        hook = create_audio_encoder_hook(
            None,
            "unused",
            device=torch.device("cpu"),
            dtype=torch.float32,
            hook_class=f"{__name__}._CPUHook",
        )
        self.assertIsInstance(hook, _CPUHook)

    def test_explicit_class_path_must_name_an_audio_hook(self):
        with self.assertRaisesRegex(TypeError, "must inherit AudioEncoderHook"):
            create_audio_encoder_hook(
                None,
                "unused",
                device=torch.device("cpu"),
                dtype=torch.float32,
                hook_class="builtins.dict",
            )

    def test_external_hook_can_register_and_construct(self):
        name = "audio-encoder-test-external"
        register_audio_encoder_hook(name)(_CPUHook)
        hook = create_audio_encoder_hook(
            name, "unused", device=torch.device("cpu"), dtype=torch.float32
        )
        self.assertIsInstance(hook, _CPUHook)


if __name__ == "__main__":
    unittest.main()
