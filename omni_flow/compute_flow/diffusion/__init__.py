# SPDX-License-Identifier: Apache-2.0
"""OmniFlow diffusion compute flow.

The DiT backend lives here. Text encoding uses the shared encoder runtime and
VAE decoding lives under :mod:`omni_flow.compute_flow.decoder.vae_decoder`.

  * ``encoder.text_encoder.role.BatchedTextEncoderRole``
  * ``sglang_backend.DiffusionSglangBackend``
  * ``decoder.vae_decoder.DiffusionVaeDecoderRole`` provides the standard
    diffusers-layout VAE stage and latent-handle lifecycle; HunyuanImage-3
    overrides only its model-specific module and stage construction.
"""

__all__: list = []
