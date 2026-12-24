# SPDX-License-Identifier: Apache-2.0
"""Minimal Llama SentencePiece tokenizer used by self-contained model runtimes."""

from __future__ import annotations

from pathlib import Path
import json

import torch


class LlamaSentencePieceTokenizer:
    """Inference-only tokenizer with the Llama BOS/EOS contract.

    SentencePiece is an encoding primitive, not a model framework.  Keeping
    this wrapper here avoids importing processor/config logic from external
    model repositories.
    """

    def __init__(
        self,
        model_file: str | Path,
        *,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        pad_token_id: int = 0,
    ) -> None:
        try:
            import sentencepiece as spm
        except ImportError as exc:
            raise RuntimeError(
                "SentencePiece is required to read tokenizer.model"
            ) from exc
        path = Path(model_file).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        self.processor = spm.SentencePieceProcessor(model_file=str(path))
        self._model_file = path
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id
        self.padding_side = "right"

    def export_native_tokenizer(self) -> str:
        """Export the checkpoint BPE with this wrapper's literal-token contract."""
        from tokenizers import Tokenizer, processors

        data = json.loads(self._model_file.with_name("tokenizer.json").read_text())
        # SentencePiece.encode does not recognize control symbols in text.
        # HF added tokens would incorrectly turn literal '<s>' into BOS.
        data["added_tokens"] = []
        backend = Tokenizer.from_str(json.dumps(data))
        bos = backend.id_to_token(self.bos_token_id)
        backend.post_processor = processors.TemplateProcessing(
            single=f"{bos} $A", special_tokens=[(bos, self.bos_token_id)]
        )
        return backend.to_str()

    def encode(
        self, text: str, *, add_special_tokens: bool = True
    ) -> list[int]:
        ids = list(self.processor.encode(text, out_type=int))
        if add_special_tokens:
            ids.insert(0, self.bos_token_id)
        return ids

    def __call__(
        self,
        text: str,
        *,
        return_tensors: str | None = None,
        padding: bool | str = False,
        add_special_tokens: bool = True,
    ):
        if padding not in (False, "do_not_pad"):
            raise ValueError("minimal tokenizer only supports unpadded single strings")
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        if return_tensors is None:
            return {"input_ids": ids, "attention_mask": [1] * len(ids)}
        if return_tensors != "pt":
            raise ValueError("minimal tokenizer only supports return_tensors='pt'")
        values = torch.tensor([ids], dtype=torch.long)
        return {"input_ids": values, "attention_mask": torch.ones_like(values)}


__all__ = ["LlamaSentencePieceTokenizer"]
