"""Regenerate tiny full SPM fixtures; inference tests also use real checkpoints.

Both models preserve byte-fallback and control/user-defined piece semantics.
Identity normalization keeps these fixtures small. Real-checkpoint differential
validation covers its complete embedded precompiled normalizer as well.
"""
import io
from pathlib import Path
import sentencepiece

corpus = ["hello world", "hello natural spoken dialogue assistant", "中文🙂 café é",
          "system repeated whitespace  abc", "123 456 !? <system> test",
          "encode byte fallback unknown"] * 10
for kind in ("bpe", "unigram"):
    writer = io.BytesIO()
    sentencepiece.SentencePieceTrainer.train(
        sentence_iterator=iter(corpus), model_writer=writer, model_type=kind,
        vocab_size=340, hard_vocab_limit=False, normalization_rule_name="identity",
        byte_fallback=True, user_defined_symbols=["<system>"], control_symbols=["<ctrl>"],
        num_threads=1, minloglevel=2,
    )
    Path(__file__).with_name(f"tiny-{kind}.model").write_bytes(writer.getvalue())
