from types import SimpleNamespace

import torch

from omni_flow.examples.hunyuan_image3_pipeline.role_impl.hunyuan_image3_diffusion import (
    _HunyuanImage3Numerics,
)
from omni_flow.examples.hunyuan_image3_pipeline.role_impl.modeling.hunyuan_image3 import (
    HunyuanImage3ForCausalLM,
    _finalize_hidden_states,
)


def _ragged_hook_model():
    model = object.__new__(HunyuanImage3ForCausalLM)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(image_token_id=128006, patch_size=1)
    model.guidance_emb = None
    model.timestep_r_emb = None
    model.time_embed = lambda values: torch.zeros((len(values), 3))
    model.timestep_emb = lambda values: values.reshape(-1, 1).expand(-1, 3)
    model.patch_embed = lambda images, _time: (
        torch.arange(
            images.shape[0] * 2 * 3, dtype=torch.float32
        ).reshape(images.shape[0], 2, 3),
        None,
        None,
    )
    model.time_embed_2 = lambda values: torch.zeros((len(values), 3))
    model.final_layer = lambda hidden, _time, _h, _w: hidden[..., 0].reshape(
        hidden.shape[0], 1, 1, 2
    )
    return model


def test_dit_pre_and_post_hooks_preserve_ragged_packed_row_boundaries():
    model = _ragged_hook_model()
    image = 128006
    ids = torch.tensor(
        [
            9, 128017, image, image, 10,
            8, 7, 6, 128017, image, image, 10,
        ]
    )
    embeddings = torch.full((12, 3), -1.0)
    extras = {
        "images": torch.zeros((2, 1, 1, 2)),
        "timesteps": torch.tensor([11.0, 22.0]),
        "first_step": False,
        "_input_ids": ids,
        "_dit_row_lengths": [5, 7],
    }

    injected = model._dit_pre_forward(embeddings, extras)

    assert extras["_dit_row_offsets"] == [0, 5]
    assert extras["_dit_img_starts"] == [2, 4]
    assert injected[1].tolist() == [11.0] * 3
    assert injected[8].tolist() == [22.0] * 3
    assert torch.equal(injected[2:4], torch.arange(6).reshape(2, 3))
    assert torch.equal(injected[9:11], torch.arange(6, 12).reshape(2, 3))
    assert torch.equal(injected[[0, 4, 5, 6, 7, 11]], embeddings[[0, 4, 5, 6, 7, 11]])

    hidden = torch.arange(12 * 3, dtype=torch.float32).reshape(12, 3)
    output = model._dit_post_forward(hidden, extras)
    assert output.hidden_states.reshape(2, 2).tolist() == [
        [6.0, 9.0],
        [27.0, 30.0],
    ]


def test_ragged_physical_batching_is_opt_in_after_h20_saturation_ab():
    assert _HunyuanImage3Numerics(
        None, None
    ).ragged_physical_batching is False
    assert _HunyuanImage3Numerics(
        None, None, ragged_physical_batching=True
    ).ragged_physical_batching is True


def test_cfg_physical_batching_defaults_to_vllm_omni_parity():
    assert _HunyuanImage3Numerics(
        None, None
    ).cfg_physical_batching is True
    assert _HunyuanImage3Numerics(
        None, None, cfg_physical_batching=False
    ).cfg_physical_batching is False


def test_cache_dit_skip_final_norm_accepts_residual_free_hidden_states():
    hidden = torch.tensor([1.0])

    class Norm:
        def __call__(self, value, residual=None):
            if residual is None:
                return value + 2
            return value + residual + 2, residual

    assert _finalize_hidden_states(Norm(), hidden, None).item() == 3
    assert _finalize_hidden_states(Norm(), hidden, hidden).item() == 4


def test_dit_cond_timestep_injects_zero_and_preserves_gen_timestep():
    model = _ragged_hook_model()
    image = 128006
    timestep_token = 128017
    ids = torch.tensor(
        [9, timestep_token, image, 128077, image, 8, timestep_token, image, image, 10]
    )
    embeddings = torch.full((ids.shape[0], 3), -1.0)
    extras = {
        "images": torch.zeros((1, 1, 1, 2)),
        "timesteps": torch.tensor([15.0]),
        "first_step": False,
        "_input_ids": ids,
        "_dit_row_lengths": [int(ids.shape[0])],
        "vae_latents": [torch.full((1, 3), 2.0)],
        "image_embeds": [torch.full((1, 3), 3.0)],
    }
    injected = model._inject_cond_image_embeds(
        input_ids=ids, input_embeds=embeddings, extra=extras
    )
    injected = model._inject_cond_timestep_embeds(ids, injected)
    injected = model._dit_pre_forward(injected, extras)
    assert injected[1].tolist() == [0.0, 0.0, 0.0]
    assert injected[2].tolist() == [2.0, 2.0, 2.0]
    assert injected[4].tolist() == [3.0, 3.0, 3.0]
    assert injected[6].tolist() == [15.0, 15.0, 15.0]
