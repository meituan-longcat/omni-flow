"""Compatibility exports for the Compute Flow native Wan VAE."""

from omni_flow.compute_flow.utils.modeling.wan_vae import (
    Wan2_2_VAE,
    WanVideoVAE,
    build_wan_vae,
    load_wan_vae_weights,
)

__all__ = [
    "Wan2_2_VAE",
    "WanVideoVAE",
    "build_wan_vae",
    "load_wan_vae_weights",
]
