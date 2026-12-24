"""Frozen effective assets retain the independent HF encode/decode oracle."""
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import signal
import threading
import time
from types import MethodType

import pytest
from tokenizers import AddedToken, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from ..tokenizer_asset import FrozenTokenizer, export_tokenizer_asset, write_tokenizer_asset


def source(layout):
    if layout == "wordpiece":
        backend = Tokenizer(models.WordPiece({"[UNK]": 0, "hello": 1, "world": 2,
            "!": 3, "[EOS]": 4, "'": 5, "s": 6}, unk_token="[UNK]"))
        backend.normalizer = normalizers.Sequence([normalizers.NFKC(), normalizers.Lowercase()])
        backend.pre_tokenizer = pre_tokenizers.Whitespace()
        backend.decoder = decoders.WordPiece(prefix="##", cleanup=False)
    else:
        backend = Tokenizer(models.BPE(unk_token="[UNK]"))
        backend.normalizer = normalizers.NFKC()
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        backend.decoder = decoders.ByteLevel()
        backend.train_from_iterator(["hello world ! it's fine .", "中文🙂 café\n \t", "second{0.5}:"],
            trainers.BpeTrainer(vocab_size=300, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                special_tokens=["[UNK]", "[EOS]"]))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", eos_token="[EOS]")
    tokenizer.add_tokens([AddedToken("<runtime-added>", lstrip=True, normalized=False)])
    tokenizer.clean_up_tokenization_spaces = True
    tokenizer.clean_up_tokenization_spaces_for_bpe_even_though_it_will_corrupt_output = False
    return tokenizer


@pytest.mark.parametrize("layout", ["wordpiece", "bytelevel"])
def test_effective_asset_matches_hf_for_complete_and_partial_spans(layout):
    hf = source(layout)
    asset = export_tokenizer_asset(hf)
    with FrozenTokenizer(asset) as codec:
        for text in ["", "HELLO world !", "it's fine .", "中文🙂 café\n \t", "x <runtime-added>", "second{0.5}:"]:
            for special in (False, True):
                ids = hf.encode(text, add_special_tokens=special)
                assert codec.encode(text, add_special_tokens=special) == ids
                for end in range(len(ids) + 1):
                    # Every prefix and each singleton includes incomplete UTF8
                    # byte spans. Each is independent whole-span HF decoding.
                    for span in (ids[:end], ids[end:end + 1]):
                        for skip in (False, True):
                            for cleanup in (None, False, True):
                                options = {"skip_special_tokens": skip}
                                if cleanup is not None:
                                    options["clean_up_tokenization_spaces"] = cleanup
                                assert codec.decode(span, **options) == hf.decode(span, **options)
        eos = hf.eos_token_id
        assert codec.decode([eos], skip_special_tokens=False) == hf.decode([eos], skip_special_tokens=False)
        assert codec.decode([eos], skip_special_tokens=True) == ""


def test_publication_integrity_source_binding_and_immutability(tmp_path):
    asset = export_tokenizer_asset(source("bytelevel"), source=tmp_path,
                                   loader_options={"trust_remote_code": True})
    path = tmp_path / "snapshot.json"
    write_tokenizer_asset(path, asset)
    before = path.stat().st_mtime_ns
    write_tokenizer_asset(path, asset)
    assert path.stat().st_mtime_ns == before
    with FrozenTokenizer.from_file(path, expected_source=tmp_path,
                                    expected_loader_options={"trust_remote_code": True}) as codec:
        assert codec.encode("hello")
    with pytest.raises(ValueError, match="source"):
        FrozenTokenizer.from_file(path, expected_source=tmp_path / "another")
    with pytest.raises(ValueError, match="loader options"):
        FrozenTokenizer.from_file(path, expected_loader_options={"use_fast": False})
    corrupted = copy.deepcopy(asset)
    corrupted["payload_json"] += " "
    with pytest.raises(ValueError, match="digest"):
        FrozenTokenizer(corrupted)
    changed = export_tokenizer_asset(source("wordpiece"))
    with pytest.raises(FileExistsError, match="immutable"):
        write_tokenizer_asset(path, changed)
    assert json.loads(path.read_text()) == asset
    with pytest.raises(ValueError):
        FrozenTokenizer.from_file(tmp_path / "absent")
    unsupported = copy.deepcopy(asset)
    payload = json.loads(unsupported["payload_json"])
    payload["schema"] = "future/v2"
    unsupported["payload_json"] = json.dumps(payload)
    unsupported["sha256"] = hashlib.sha256(unsupported["payload_json"].encode()).hexdigest()
    with pytest.raises(ValueError, match="schema"):
        FrozenTokenizer(unsupported)


@pytest.mark.parametrize("name", ["encode", "encode_plus", "_encode_plus", "_batch_encode_plus",
                                  "__call__", "decode", "_decode", "clean_up_tokenization",
                                  "export_native_tokenizer"])
def test_actual_instance_overrides_are_not_exported(name):
    hf = source("bytelevel")
    original = getattr(hf, name, None)
    def altered(self, *args, **kwargs):
        return None if original is None else original(*args, **kwargs)
    altered.__module__ = "transformers.tokenization_utils_base"  # A copied label is not proof.
    setattr(hf, name, MethodType(altered, hf))
    with pytest.raises(TypeError, match="instance tokenizer override"):
        export_tokenizer_asset(hf)


def test_explicit_validation_close_and_inherited_owner():
    codec = FrozenTokenizer(export_tokenizer_asset(source("wordpiece")))
    try:
        for ids in ([True], [-1], [2**32], "hello"):
            with pytest.raises(TypeError, match="uint32"):
                codec.decode(ids)
        with pytest.raises(TypeError):
            codec.decode([], skip_special_tokens=1)
        with pytest.raises(ValueError, match="unsupported"):
            codec.encode("hello", padding=True)
        with pytest.raises(ValueError, match="unsupported"):
            codec.decode([], spaces_between_special_tokens=False)
        child = os.fork()
        if child == 0:
            signal.alarm(5)
            try:
                try:
                    codec.decode([])
                    os._exit(2)
                except RuntimeError as error:
                    assert "inherited" in str(error)
                codec.close()  # Child never touches the inherited owner's lock.
                os._exit(0)
            except BaseException:
                os._exit(3)
        assert os.waitpid(child, 0)[1] == 0
        assert codec.encode("hello") == [1]
    finally:
        codec.close()
    with pytest.raises(RuntimeError, match="closed"):
        codec.encode("hello")


def test_fresh_asset_consumer_does_not_import_hf_or_torch(tmp_path):
    path = tmp_path / "snapshot.json"
    write_tokenizer_asset(path, export_tokenizer_asset(source("wordpiece")))
    script = """import sys
import signal
import threading
import time
from omni_flow.compute_flow.entry.preprocess.tokenizer_asset import FrozenTokenizer
with FrozenTokenizer.from_file(sys.argv[1]) as codec:
    assert codec.encode('hello') == [1]
    assert codec.decode([1]) == 'hello'
assert not any(name in sys.modules for name in ('transformers','torch','sglang'))
"""
    subprocess.run([sys.executable, "-c", script, str(path)], check=True, timeout=30)


def test_runtime_contract_and_digest_remain_native(tmp_path):
    asset = export_tokenizer_asset(source("wordpiece"), loader_options={"tiny": 1e-6})
    # Whitespace and floating point spelling are by-value producer bytes.
    payload = json.loads(asset["payload_json"])
    asset["payload_json"] = json.dumps(payload, indent=2).replace("1e-06", "0.000001")
    asset["sha256"] = hashlib.sha256(asset["payload_json"].encode()).hexdigest()
    with FrozenTokenizer(asset) as codec:
        assert type(codec).__module__ == "builtins" or "rust" in type(codec).__module__
        for name in ("_pid", "_closed", "_defaults", "_native"):
            assert not hasattr(codec, name)
        assert codec.encode("hello") == [1]


def test_close_fences_inflight_cpu_and_fork_never_waits_on_inherited_lock():
    codec = FrozenTokenizer(export_tokenizer_asset(source("wordpiece")))
    started = threading.Event()
    results = []
    def encode():
        started.set()
        results.append(codec.encode("hello " * 400000, add_special_tokens=False))
    worker = threading.Thread(target=encode)
    worker.start()
    started.wait()
    # The long native encode releases the GIL. A child inherited while its
    # parent may hold the mutex must reject before accessing that mutex.
    time.sleep(0.03)
    child = os.fork()
    if child == 0:
        signal.alarm(5)
        try:
            try:
                codec.encode("hello")
                os._exit(2)
            except RuntimeError:
                codec.close()
                os._exit(0)
        except BaseException:
            os._exit(3)
    codec.close()
    worker.join(10)
    assert not worker.is_alive()
    assert os.waitpid(child, 0)[1] == 0
    assert len(results) == 1 and results[0] == [1] * 400000
    with pytest.raises(RuntimeError, match="closed"):
        codec.decode([])


def test_same_owner_concurrent_readers_and_close_drain():
    codec = FrozenTokenizer(export_tokenizer_asset(source("wordpiece")))
    barrier = threading.Barrier(5)
    results, errors = [], []
    def work():
        barrier.wait()
        try:
            results.append(codec.encode("hello " * 200000, add_special_tokens=False))
        except RuntimeError as error:
            errors.append(str(error))
    workers = [threading.Thread(target=work) for _ in range(4)]
    for worker in workers:
        worker.start()
    barrier.wait()
    time.sleep(0.03)
    codec.close()
    for worker in workers:
        worker.join(10)
        assert not worker.is_alive()
    assert results
    assert len(results) + len(errors) == 4
    assert all(ids == [1] * 200000 for ids in results)
    assert all("closed" in error for error in errors)


@pytest.mark.parametrize("key,value", [
    ("capabilities", ["encode", "decode", "chat"]),
    ("defaults", {"add_special_tokens": True, "skip_special_tokens": False,
                  "clean_up_tokenization_spaces": 1, "cleanup_for_bpe": True}),
    ("provenance", []),
    ("tokenizer_json", "{bad JSON"),
])
def test_native_rejects_unsupported_or_invalid_payloads(key, value):
    asset = export_tokenizer_asset(source("wordpiece"))
    payload = json.loads(asset["payload_json"])
    payload[key] = value
    asset["payload_json"] = json.dumps(payload)
    asset["sha256"] = hashlib.sha256(asset["payload_json"].encode()).hexdigest()
    with pytest.raises(ValueError):
        FrozenTokenizer(asset)
