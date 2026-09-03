from pathlib import Path

import pytest
import torch

from omni_flow.examples.lance_pipeline.role_impl.lance_vision import (
    apply_rotary_pos_emb_flashatt,
)


ROOT = Path(__file__).parents[1]


def _reference_non_interleaved_rope(
    value: torch.Tensor,
    cos_half: torch.Tensor,
    sin_half: torch.Tensor,
) -> torch.Tensor:
    first, second = value.float().chunk(2, dim=-1)
    cos_half = cos_half[None, :, None, :]
    sin_half = sin_half[None, :, None, :]
    return torch.cat(
        (
            first * cos_half - second * sin_half,
            first * sin_half + second * cos_half,
        ),
        dim=-1,
    ).to(value.dtype)


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
def test_lance_flash_attention_rotary_uses_equivalent_torch_math_on_cpu(dtype):
    generator = torch.Generator().manual_seed(17)
    q = torch.randn(2, 5, 3, 8, generator=generator).to(dtype)
    k = torch.randn(2, 5, 3, 8, generator=generator).to(dtype)
    angles = torch.randn(5, 4, generator=generator)
    cos_half, sin_half = angles.cos(), angles.sin()
    cos = torch.cat((cos_half, cos_half), dim=-1)
    sin = torch.cat((sin_half, sin_half), dim=-1)

    actual_q, actual_k = apply_rotary_pos_emb_flashatt(q, k, cos, sin)

    torch.testing.assert_close(
        actual_q, _reference_non_interleaved_rope(q, cos_half, sin_half)
    )
    torch.testing.assert_close(
        actual_k, _reference_non_interleaved_rope(k, cos_half, sin_half)
    )
    assert actual_q.dtype == q.dtype
    assert actual_k.dtype == k.dtype


def test_lance_vision_does_not_import_flash_attn_rotary_triton_kernel():
    source = (ROOT / "role_impl/lance_vision.py").read_text(encoding="utf-8")

    assert "flash_attn.layers.rotary" not in source
    assert "return apply_rotary_pos_emb_vision(q, k, cos, sin)" in source
