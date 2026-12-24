"""Sampling seed helpers shared by TTS model integrations."""

from __future__ import annotations

import hashlib
import os


from omni_flow.compute_flow.defaults import SAMPLING_SEED_MASK


def new_sampling_seed() -> int:
    return int.from_bytes(os.urandom(4), "little") & SAMPLING_SEED_MASK


def derive_sampling_seed(namespace: str, seed: object, label: str) -> int:
    value = f"{namespace}:{seed}:{label}".encode("utf-8")
    digest = hashlib.blake2b(value, digest_size=8).digest()
    return int.from_bytes(digest, "little") & SAMPLING_SEED_MASK
