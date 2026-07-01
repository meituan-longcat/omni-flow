# SPDX-License-Identifier: Apache-2.0
"""OmniFlow diffusion compute flow.

Three role-impl modules drive the split pipeline. Each backend is fully
self-contained — no shared base class, no shared stage abstraction; only
pure static helpers in ``_common`` are shared.

  * ``text_encoder_backend.TextEncoderBackend``
  * ``sglang_backend.DiffusionSglangBackend``
  * ``vae_backend.VaeBackend`` (abstract base) + concrete subclasses:
    - ``vae_backend.DiffusersVaeBackend`` (FLUX / diffusers-layout)
    - ``examples.hunyuan_image3_pipeline.role_impl.hunyuan_vae.HunyuanImage3VaeBackend``
      (LLM-backbone)
"""

__all__: list = []
