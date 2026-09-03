"""Decoder-only PersonaPlex Mimi model definition."""

from __future__ import annotations

from omni_flow.examples.personaplex.role_impl.modeling.streaming_mimi import (
    PersonaPlexMimiCodec,
)


class PersonaPlexMimiDecoder(PersonaPlexMimiCodec):
    """Mimi quantizer, upsampler, decoder transformer and SEANet decoder."""

    def __init__(self, *args, **kwargs) -> None:
        kwargs["component"] = "decoder"
        super().__init__(*args, **kwargs)


__all__ = ["PersonaPlexMimiDecoder"]
