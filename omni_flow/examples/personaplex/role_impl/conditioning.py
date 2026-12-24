"""Voice/persona loading shared by the role and external SGLang model."""

from __future__ import annotations

import hashlib
import io
import tarfile
from pathlib import Path
from typing import Any

import torch

from .policy import AUDIO_SILENCE_FRAME_CNT, ZERO_TEXT_TOKEN


def load_sentencepiece(model_path: str):
    import sentencepiece

    path = Path(model_path) / "tokenizer_spm_32k_3.model"
    if not path.is_file():
        raise FileNotFoundError(f"PersonaPlex tokenizer not found: {path}")
    return sentencepiece.SentencePieceProcessor(str(path))


def load_voice_state(model_path: str, voice: str) -> dict[str, Any]:
    root = Path(model_path)
    safe_name = Path(voice).name
    if safe_name != voice or not safe_name:
        raise ValueError("voice must be a bundled file name, not a path")
    for candidate in (root / "voices" / safe_name, root / safe_name):
        if candidate.is_file():
            value = torch.load(candidate, map_location="cpu", weights_only=True)
            if isinstance(value, dict):
                return value
            raise ValueError(f"voice bundle is not a mapping: {candidate}")
    archive = root / "voices.tgz"
    if archive.is_file():
        with tarfile.open(archive, "r:gz") as tar:
            member = next(
                (m for m in tar.getmembers() if m.isfile() and Path(m.name).name == safe_name),
                None,
            )
            if member is not None:
                stream = tar.extractfile(member)
                if stream is None:
                    raise FileNotFoundError(f"voice prompt {safe_name!r} is unreadable")
                value = torch.load(io.BytesIO(stream.read()), map_location="cpu", weights_only=True)
                if isinstance(value, dict):
                    return value
                raise ValueError(f"voice bundle {safe_name!r} is not a mapping")
    raise FileNotFoundError(f"voice prompt {safe_name!r} not found under {root}")


def has_voice_assets(model_path: str) -> bool:
    """Whether this checkpoint supports PersonaPlex voice-prompt prefill.

    The original Kyutai Moshiko checkpoint has a fixed trained voice and ships
    no voice bundle. PersonaPlex checkpoints add ``voices/`` or ``voices.tgz``.
    """

    root = Path(model_path)
    return (root / "voices").is_dir() or (root / "voices.tgz").is_file()


def voice_row_counts(model_path: str) -> dict[str, int]:
    """Inspect bundled voice files once at startup to map voice -> row count."""
    if not has_voice_assets(model_path):
        return {}
    root = Path(model_path)
    counts: dict[str, int] = {}
    voices_dir = root / "voices"
    if voices_dir.is_dir():
        for candidate in sorted(voices_dir.iterdir()):
            if candidate.is_file():
                counts[candidate.name] = int(voice_embeddings(model_path, candidate.name).shape[0])
        if counts:
            return counts
    archive = root / "voices.tgz"
    if archive.is_file():
        with tarfile.open(archive, "r:gz") as tar:
            for member in tar.getmembers():
                if not member.isfile():
                    continue
                name = Path(member.name).name
                if name and name not in counts:
                    stream = tar.extractfile(member)
                    if stream is None:
                        continue
                    value = torch.load(io.BytesIO(stream.read()), map_location="cpu", weights_only=True)
                    if isinstance(value, dict) and isinstance(value.get("embeddings"), torch.Tensor):
                        emb = value["embeddings"]
                        if emb.numel() > 0 and emb.ndim >= 2:
                            counts[name] = int(emb.reshape(-1, emb.shape[-1]).shape[0])
    return counts


def prefill_token_ids(prompt_token_ids: list[int]) -> list[int]:
    """Consume the native prefill result, including an explicitly empty list.

    System text and tokenization have already been prepared by the native
    business hook. Model computation must never reload a tokenizer or infer
    whether a missing/empty token list requires more request preparation.
    """
    if not isinstance(prompt_token_ids, list) or any(
        type(value) is not int or not 0 <= value <= 0xffffffff
        for value in prompt_token_ids
    ):
        raise ValueError("prefill requires prepared uint32 prompt_token_ids")
    silence = [ZERO_TEXT_TOKEN] * AUDIO_SILENCE_FRAME_CNT
    return [*silence, *prompt_token_ids, *silence]


def voice_embeddings(model_path: str, voice: str) -> torch.Tensor:
    value = load_voice_state(model_path, voice).get("embeddings")
    if not isinstance(value, torch.Tensor) or value.numel() == 0 or value.ndim < 2:
        raise ValueError(f"voice prompt {voice!r} has no embeddings")
    return value.detach().reshape(-1, value.shape[-1]).cpu().contiguous()


def optional_voice_embeddings(model_path: str, voice: str) -> torch.Tensor | None:
    if not has_voice_assets(model_path):
        return None
    return voice_embeddings(model_path, voice)


def conditioning_fingerprint(model_path: str, voice: str, persona: str) -> str:
    embeddings = optional_voice_embeddings(model_path, voice)
    digest = hashlib.blake2b(digest_size=20)
    digest.update(voice.encode("utf-8"))
    digest.update(persona.encode("utf-8"))
    if embeddings is None:
        digest.update(b"fixed-moshiko-voice")
    else:
        digest.update(str(tuple(embeddings.shape)).encode("ascii"))
        digest.update(embeddings.float().numpy().tobytes())
    return digest.hexdigest()


def prefill_placeholder_ids(
    model_path: str,
    voice: str,
    prompt_token_ids: list[int],
) -> list[int]:
    if not has_voice_assets(model_path):
        # Legacy Moshiko has a fixed trained voice and no conditioner. Its
        # realtime stream starts from exactly one all-initial-token frame.
        return [ZERO_TEXT_TOKEN]
    embeddings = optional_voice_embeddings(model_path, voice)
    count = 0 if embeddings is None else int(embeddings.shape[0])
    token_count = len(prefill_token_ids(prompt_token_ids))
    # The real token/audio combination is represented by the dense embedding;
    # history IDs are homogeneous placeholders so join_input can replace the
    # complete source span atomically.
    # One extra live-seam position is processed before the first sample. Later
    # graph calls reconstruct that seam from the completed discrete history row.
    return [ZERO_TEXT_TOKEN] * (count + token_count + 1)


__all__ = [
    "conditioning_fingerprint",
    "has_voice_assets",
    "load_sentencepiece",
    "load_voice_state",
    "prefill_placeholder_ids",
    "prefill_token_ids",
    "optional_voice_embeddings",
    "voice_embeddings",
    "voice_row_counts",
]
