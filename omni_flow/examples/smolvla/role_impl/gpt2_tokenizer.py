# SPDX-License-Identifier: Apache-2.0
"""Small file-backed GPT-2 BPE tokenizer without Transformers/tokenizers."""

from __future__ import annotations

import json
from pathlib import Path

import torch


def _bytes_to_unicode() -> dict[int, str]:
    values = list(range(ord("!"), ord("~") + 1))
    values += list(range(ord("¡"), ord("¬") + 1))
    values += list(range(ord("®"), ord("ÿ") + 1))
    characters = values[:]
    extra = 0
    for byte in range(256):
        if byte not in values:
            values.append(byte)
            characters.append(256 + extra)
            extra += 1
    return dict(zip(values, map(chr, characters), strict=True))


def _pairs(word: tuple[str, ...]) -> set[tuple[str, str]]:
    return set(zip(word, word[1:]))


class GPT2BPETokenizer:
    def __init__(
        self,
        root: str | Path,
        *,
        pad_token_id: int = 2,
        truncation_side: str = "left",
    ) -> None:
        root = Path(root).expanduser().resolve()
        with (root / "vocab.json").open("r", encoding="utf-8") as stream:
            self.encoder = {str(k): int(v) for k, v in json.load(stream).items()}
        with (root / "added_tokens.json").open("r", encoding="utf-8") as stream:
            self.added_tokens = {str(k): int(v) for k, v in json.load(stream).items()}
        merges = (root / "merges.txt").read_text(encoding="utf-8").splitlines()[1:]
        self.bpe_ranks = {
            tuple(line.split()): rank
            for rank, line in enumerate(merges)
            if line and not line.startswith("#")
        }
        try:
            import regex
        except ImportError as exc:
            raise RuntimeError("the regex package is required by GPT-2 BPE") from exc
        self.pattern = regex.compile(
            r"'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
        )
        self.special_pattern = regex.compile(
            "(" + "|".join(regex.escape(k) for k in sorted(self.added_tokens, key=len, reverse=True)) + ")"
        )
        self.byte_encoder = _bytes_to_unicode()
        self.cache: dict[str, str] = {}
        self.pad_token_id = pad_token_id
        self.padding_side = "right"
        self.truncation_side = truncation_side

    def export_native_tokenizer(self) -> str:
        """Use the same byte alphabet, merge ordering and literal special tokens."""
        from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers

        merges = sorted(self.bpe_ranks, key=self.bpe_ranks.__getitem__)
        backend = Tokenizer(models.BPE(vocab=self.encoder, merges=merges))
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        for token, expected_id in sorted(self.added_tokens.items(), key=lambda item: item[1]):
            backend.add_special_tokens([AddedToken(token, normalized=False, special=True)])
            if backend.token_to_id(token) != expected_id:
                raise ValueError(f"native added-token ID differs for {token!r}")
        return backend.to_str()

    def _bpe(self, token: str) -> str:
        cached = self.cache.get(token)
        if cached is not None:
            return cached
        word = tuple(token)
        pairs = _pairs(word)
        if not pairs:
            return token
        while True:
            pair = min(pairs, key=lambda item: self.bpe_ranks.get(item, float("inf")))
            if pair not in self.bpe_ranks:
                break
            first, second = pair
            merged: list[str] = []
            index = 0
            while index < len(word):
                try:
                    next_index = word.index(first, index)
                except ValueError:
                    merged.extend(word[index:])
                    break
                merged.extend(word[index:next_index])
                index = next_index
                if index < len(word) - 1 and word[index + 1] == second:
                    merged.append(first + second)
                    index += 2
                else:
                    merged.append(word[index])
                    index += 1
            word = tuple(merged)
            if len(word) == 1:
                break
            pairs = _pairs(word)
        output = " ".join(word)
        self.cache[token] = output
        return output

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for part in self.special_pattern.split(text):
            if not part:
                continue
            if part in self.added_tokens:
                ids.append(self.added_tokens[part])
                continue
            for token in self.pattern.findall(part):
                encoded = "".join(self.byte_encoder[value] for value in token.encode("utf-8"))
                ids.extend(self.encoder[piece] for piece in self._bpe(encoded).split(" "))
        return ids

    def __call__(
        self,
        text: str,
        *,
        padding: bool | str = False,
        max_length: int | None = None,
        truncation: bool = False,
        return_tensors: str | None = None,
    ):
        ids = self.encode(text)
        if truncation and max_length is not None and len(ids) > max_length:
            ids = ids[-max_length:] if self.truncation_side == "left" else ids[:max_length]
        attention = [1] * len(ids)
        if padding == "max_length":
            if max_length is None:
                raise ValueError("max_length is required for max_length padding")
            amount = max_length - len(ids)
            if amount < 0:
                raise ValueError("token sequence exceeds max_length without truncation")
            pads = [self.pad_token_id] * amount
            zeros = [0] * amount
            if self.padding_side == "right":
                ids += pads
                attention += zeros
            else:
                ids = pads + ids
                attention = zeros + attention
        if return_tensors is None:
            return {"input_ids": ids, "attention_mask": attention}
        if return_tensors != "pt":
            raise ValueError("GPT2BPETokenizer only supports return_tensors='pt'")
        return {
            "input_ids": torch.tensor([ids], dtype=torch.long),
            "attention_mask": torch.tensor([attention], dtype=torch.long),
        }


__all__ = ["GPT2BPETokenizer"]
