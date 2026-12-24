import asyncio
from omni_flow.compute_flow.utils.compute_executor import ComputeExecutor
from unittest.mock import AsyncMock

import hashlib
from types import SimpleNamespace

from PIL import Image
import torch

from omni_flow.compute_flow.decoder.vae_decoder.base import (
    VaeDecoderOutput,
    VaeDecoderRequest,
    VaeDecoderRole,
    save_image,
)


def test_save_image_accepts_minus_one_to_one_tensor(tmp_path):
    target = tmp_path / "tensor.png"
    image = torch.tensor([
        [[-1.0, 1.0], [-1.0, 1.0]],
        [[0.0, 0.0], [0.0, 0.0]],
        [[1.0, -1.0], [1.0, -1.0]],
    ])
    save_image(image, str(target))
    loaded = Image.open(target)
    assert loaded.size == (2, 2)
    assert loaded.mode == "RGB"


def test_fast_png_compression_preserves_exact_pixels(tmp_path):
    image = torch.linspace(-1.0, 1.0, 3 * 31 * 47).reshape(3, 31, 47)
    fast_target = tmp_path / "fast.png"
    compact_target = tmp_path / "compact.png"

    save_image(image, str(fast_target), png_compress_level=1)
    save_image(image, str(compact_target), png_compress_level=6)

    fast = Image.open(fast_target)
    compact = Image.open(compact_target)
    assert fast.size == compact.size == (47, 31)
    assert hashlib.sha256(fast.tobytes()).digest() == hashlib.sha256(
        compact.tobytes()
    ).digest()


def test_longcat_style_empty_output_dir_preserves_relative_filename():
    role = object.__new__(VaeDecoderRole)
    role.output_dir = ""
    meta = SimpleNamespace(session_id="session", gc_id="request-12345678")
    result = VaeDecoderOutput(filename="12345678")
    assert role._resolve_output_path(meta, result) == "12345678.png"


def test_decoder_normalizes_default_latent_transport_and_metadata():
    class Decoder(VaeDecoderRole):
        def _initialize_decoder(self):
            pass

        def _decode_batch(self, batch):
            request = batch.metadata["requests"][0]
            meta = batch.metadata["metas"][0]
            assert tuple(batch.tensors["latents"].shape) == (1, 1, 2, 2)
            assert request.metadata == {"task": "text2img"}
            assert meta.session_id == "session"
            return batch.tensors["latents"]

    role = Decoder.__new__(Decoder)
    role.device = torch.device("cpu")
    role.dtype = torch.float32
    role.device_adapter = SimpleNamespace(
        activate=lambda: None,
        autocast=lambda **_kwargs: torch.autocast("cpu", enabled=False),
    )
    role.graph_runner = SimpleNamespace(
        is_captured=lambda _key: False,
        capture=lambda *_args: False,
        run=lambda _key, tensors, forward: forward(tensors),
    )
    meta = SimpleNamespace(session_id="session")
    output = role._decode_to_output(
        meta,
        {
            "latent": [[torch.zeros(1, 2, 2)]],
            "decode_metadata_json": ['{"task":"text2img"}'],
        },
    )
    assert isinstance(output, VaeDecoderOutput)
    assert torch.equal(output.image, torch.zeros(1, 2, 2))


def test_decoder_groups_mixed_shapes_without_padding():
    class Decoder(VaeDecoderRole):
        def _initialize_decoder(self):
            pass

        def _decode_batch(self, batch):
            return batch.tensors["latents"]

    role = Decoder.__new__(Decoder)
    role.device = torch.device("cpu")
    role.dtype = torch.float32
    role.device_adapter = SimpleNamespace(
        activate=lambda: None,
        autocast=lambda **_kwargs: torch.autocast("cpu", enabled=False),
    )
    role.graph_runner = SimpleNamespace(
        is_captured=lambda _key: False,
        capture=lambda *_args: False,
        run=lambda _key, tensors, forward: forward(tensors),
    )
    role._decoder_initialized = True
    role._forward_executor = ComputeExecutor(1)
    role.memory_manager = SimpleNamespace(
        get_real_tensor_async=AsyncMock(side_effect=lambda value, **_kwargs: value),
    )
    groups = []
    original = role._decode_request_group

    def record_group(metas, requests):
        groups.append([tuple(request.latent.shape) for request in requests])
        return original(metas, requests)

    role._decode_request_group = record_group
    role._publish_result = AsyncMock(side_effect=lambda meta, result: {
        "shape": tuple(result.image.shape),
        "gc_id": meta.gc_id,
    })
    meta = lambda rid: SimpleNamespace(gc_id=rid, session_id="session")
    try:
        output = asyncio.run(
            role.decode(
                {
                    "a": (meta("a"), {"latent": torch.zeros(1, 2, 2)}),
                    "b": (meta("b"), {"latent": torch.zeros(1, 3, 4)}),
                    "c": (meta("c"), {"latent": torch.zeros(1, 2, 2)}),
                }
            )
        )
    finally:
        asyncio.run(role._forward_executor.close())

    assert groups == [
        [(1, 2, 2), (1, 2, 2)],
        [(1, 3, 4)],
    ]
    assert output == {
        "a": {"shape": (1, 2, 2), "gc_id": "a"},
        "b": {"shape": (1, 3, 4), "gc_id": "b"},
        "c": {"shape": (1, 2, 2), "gc_id": "c"},
    }


def test_decoder_default_collation_rejects_cross_shape_padding():
    role = object.__new__(VaeDecoderRole)
    requests = [
        VaeDecoderRequest(torch.zeros(1, 2, 2), {}),
        VaeDecoderRequest(torch.zeros(1, 3, 4), {}),
    ]
    try:
        role._collate_decode_requests(requests)
    except ValueError as exc:
        assert "one latent shape" in str(exc)
    else:  # pragma: no cover - assertion helper without pytest dependency
        raise AssertionError("cross-shape VAE collation should fail")
