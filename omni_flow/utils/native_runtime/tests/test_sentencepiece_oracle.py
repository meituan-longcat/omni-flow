"""Compare the real Rust owner with the independent upstream Python oracle.

Set OMNI_FLOW_SENTENCEPIECE_FIXTURE_BIN to the built sentencepiece_fixture
example. An optional OMNI_FLOW_SENTENCEPIECE_MODEL adds a real checkpoint.
No model weights, GPU, daemon or Python request tokenizer owner is involved.
"""
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess

import pytest
import sentencepiece


MODELS = [Path(__file__).with_name("text_codec_data") / f"tiny-{kind}.model" for kind in ("bpe", "unigram")]
if os.environ.get("OMNI_FLOW_SENTENCEPIECE_MODEL"):
    MODELS.append(Path(os.environ["OMNI_FLOW_SENTENCEPIECE_MODEL"]))


@pytest.mark.parametrize("model", MODELS, ids=lambda p: p.name)
def test_full_native_model_matches_sentencepiece_after_source_removal(model, tmp_path):
    binary = os.environ.get("OMNI_FLOW_SENTENCEPIECE_FIXTURE_BIN")
    if not binary:
        pytest.skip("requires the built shared native sentencepiece_fixture example")
    data = model.read_bytes()
    oracle = sentencepiece.SentencePieceProcessor(model_proto=data)
    copied = tmp_path / "startup.model"
    shutil.copyfile(model, copied)
    worker = subprocess.Popen([binary, str(copied)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True, encoding="utf-8")
    try:
        header = json.loads(worker.stdout.readline())
        assert header == {"sha256": hashlib.sha256(data).hexdigest(),
                          "vocabulary_size": oracle.get_piece_size()}
        copied.unlink()  # Every later request must use the retained full model.
        cases = ["", " ", "\n\t\r\u0085\u001c", "hello  world", "中文🙂 café e\u0301",
                 "\x00a\r\nb", "<s><unk></s><ctrl><system>",
                 "<system> helpful assistant <system>", "You are a helpful, natural spoken-dialogue assistant.",
                 "你好\U00010fff\U0010ffff", "user_defined <system> suffix", "１２３ ﬀ ﬁ ＡＢＣ"]
        # Arbitrary byte-fallback, normalization, punctuation and multilingual
        # spans; deterministic sampling, rather than just the trained corpus.
        rng = random.Random(73)
        alphabet = " abcXYZ0129\n\r\t!?<>🙂中文é\u0301\x00\u00a0\u001c\u2028"
        cases += ["".join(rng.choices(alphabet, k=rng.randrange(0, 256))) for _ in range(512)]
        for text in cases:
            worker.stdin.write(json.dumps(text, ensure_ascii=False) + "\n")
            worker.stdin.flush()
            response = worker.stdout.readline()
            assert response, (worker.poll(), worker.stderr.read())
            assert json.loads(response) == oracle.encode(text), repr(text)
        worker.stdin.close()
        assert worker.wait(timeout=10) == 0, worker.stderr.read()
    finally:
        if worker.poll() is None:
            worker.kill()
        worker.wait(timeout=10)
