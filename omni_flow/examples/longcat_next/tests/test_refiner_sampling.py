from types import MethodType, SimpleNamespace

import pytest
import torch
from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution

from omni_flow.examples.longcat_next.decoder.omni_gen2_new.image_refiner import RefinerPipeline


class Vae:
    dtype = torch.float32
    config = SimpleNamespace(latent_channels=4)

    def encode(self, image):
        mean = image.mean(1, keepdim=True).repeat(1, 4, 1, 1)
        return SimpleNamespace(latent_dist=DiagonalGaussianDistribution(
            torch.cat((mean, torch.zeros_like(mean)), dim=1)))

    def decode(self, latents, return_dict=False):
        return (latents[:, :3],)


class Transformer:
    dtype = torch.float32
    config = SimpleNamespace(in_channels=4)

    def forward(self, latents, timestep, text, freqs, mask, ref_image_hidden_states=None):
        return torch.stack([row[0] for row in ref_image_hidden_states])

    __call__ = forward


class Scheduler:
    config = SimpleNamespace(use_dynamic_shifting=False)
    order = 1

    def set_timesteps(self, num_inference_steps, device=None):
        self.timesteps = torch.ones(num_inference_steps, device=device)

    def step(self, prediction, timestep, latents, return_dict=False):
        return (latents - prediction * 0.1,)


def render(image, seeds):
    # Exercise the actual pipeline, VAE posterior, and noise creation; only the
    # expensive learned networks and scheduler are replaced with simple math.
    pipeline = SimpleNamespace(
        vae=Vae(), transformer=Transformer(), scheduler=Scheduler(),
        cond_proj=torch.nn.Identity(), patch_size=1, vae_scale_factor=1,
        _interrupt=False, _get_freqs_cis=lambda **kwargs: None,
        _looks_like_latents=RefinerPipeline._looks_like_latents,
        image_processor=SimpleNamespace(postprocess=lambda image, **kwargs: image),
    )
    for name in ("_preprocess_to_vae_range", "_encode_image_to_latents"):
        setattr(pipeline, name, MethodType(getattr(RefinerPipeline, name), pipeline))
    generators = [torch.Generator().manual_seed(seed) for seed in seeds]
    return RefinerPipeline._denoise_once(
        pipeline, torch.zeros(len(seeds), 2, 4), image,
        num_inference_steps=1, generator=generators, output_type="pt",
        enable_processor_bar=False,
    )


def test_seeded_refiner_ignores_unrelated_global_rng_use():
    image = torch.zeros(1, 3, 8, 8)
    first = render(image, [42])
    torch.randn(123)
    torch.testing.assert_close(render(image, [42]), first, rtol=0, atol=0)


def test_seeded_refiner_does_not_advance_global_rng():
    before = torch.random.get_rng_state().clone()
    render(torch.zeros(1, 3, 8, 8), [42])
    assert torch.equal(torch.random.get_rng_state(), before)


@pytest.mark.parametrize("shared_image", [False, True])
def test_refiner_request_streams_survive_batching_and_reordering(shared_image):
    images = torch.zeros(1 if shared_image else 2, 3, 8, 8)
    if not shared_image:
        images[1] = 0.25
    seeds = [42, 91]
    batched = render(images, seeds)
    serial = torch.cat([render(images[:1] if shared_image else images[i:i+1], [seed])
                        for i, seed in enumerate(seeds)])
    torch.testing.assert_close(batched, serial, rtol=0, atol=0)
    reversed_images = images if shared_image else images.flip(0)
    torch.testing.assert_close(render(reversed_images, seeds[::-1]).flip(0), batched,
                               rtol=0, atol=0)
