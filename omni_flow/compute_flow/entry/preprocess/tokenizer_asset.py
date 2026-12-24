"""Immutable effective tokenizer snapshots for CPU encode/decode clients.

Export is an explicit startup operation on the consumer's real HF tokenizer.
Loading never imports Transformers or reconstructs a class from provenance.
There is no cache manager, request owner, Python executor or streaming cursor.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import tempfile
import time


_SCHEMA = "omni.encode-decode-tokenizer/v1"
_METHODS = (
    "export_native_tokenizer",
    "encode", "encode_plus", "_encode_plus", "batch_encode_plus", "_batch_encode_plus",
    "__call__", "decode", "_decode", "clean_up_tokenization",
    "build_inputs_with_special_tokens", "prepare_for_model", "_tokenize",
    "_convert_token_to_id", "_convert_id_to_token",
)


@contextmanager
def owned_tokenizer(tokenizer):
    """One explicit CLI owner; callers may share it until all work drains."""
    try:
        yield tokenizer
    finally:
        close = getattr(tokenizer, "close", None)
        if callable(close):
            close()


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _sha(value):
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _standard_methods(tokenizer):
    if not type(tokenizer).__module__.startswith("transformers."):
        raise TypeError("encode/decode assets require an exportable standard HF tokenizer")
    for required in ("encode", "decode"):
        if not callable(getattr(tokenizer, required, None)):
            raise TypeError(f"tokenizer has no {required} capability")
    for name in _METHODS:
        method = getattr(tokenizer, name, None)
        if method is None:
            continue
        if name in vars(tokenizer):
            raise TypeError(f"instance tokenizer override cannot be exported: {name}")
        function = getattr(method, "__func__", method)
        namespace = getattr(function, "__globals__", {}).get("__name__", "")
        if not namespace.startswith("transformers."):
            raise TypeError(f"custom tokenizer method requires an explicit native adapter: {name}")


def export_tokenizer_asset(tokenizer, *, source=None, loader_options=None):
    """Freeze the effective object, including library adjustments and defaults.

    Source-file hashes are bounded provenance, not an assertion that every HF
    dynamic dependency was enumerated. The complete by-value snapshot is the
    immutable encode/decode authority.
    """
    from .tokenizer import NativeRequestTokenizer

    _standard_methods(tokenizer)
    wrapper = NativeRequestTokenizer(tokenizer, direct=True)
    job = wrapper._decode_job([], False, None, {})
    files = {}
    if source is not None:
        directory = Path(source).expanduser().resolve()
        names = {"config.json", "tokenizer.json", "tokenizer_config.json",
                 "special_tokens_map.json", "added_tokens.json"}
        names.update(getattr(tokenizer, "vocab_files_names", {}).values())
        for name in sorted(names):
            path = directory / name
            if path.is_file():
                files[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    provenance = {
        "source": None if source is None else str(Path(source).expanduser().resolve()),
        "loader_options": dict(loader_options or {}),
        "class": f"{type(tokenizer).__module__}.{type(tokenizer).__qualname__}",
        "is_fast": bool(getattr(tokenizer, "is_fast", False)),
        "resolved_commit": getattr(tokenizer, "init_kwargs", {}).get("_commit_hash"),
        "source_files_sha256": files,
        "source_files_scope": "present standard tokenizer metadata and declared vocab_files_names",
        "transformers": version("transformers"), "tokenizers": version("tokenizers"),
    }
    payload = {
        "schema": _SCHEMA, "capabilities": ["encode", "decode"],
        "tokenizer_json": wrapper.export_native_decoder(),
        "defaults": {"add_special_tokens": True, "skip_special_tokens": False,
                     "clean_up_tokenization_spaces": job["clean_up_tokenization_spaces"],
                     "cleanup_for_bpe": job["cleanup_for_bpe"]},
        "provenance": provenance,
    }
    payload_json = _json(payload)
    return {"payload_json": payload_json,
            "sha256": hashlib.sha256(payload_json.encode("utf-8")).hexdigest()}


def write_tokenizer_asset(path, asset):
    """Atomically publish one explicit immutable startup artifact."""
    _validate(asset)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(_json(asset))
            stream.flush()
            os.fsync(stream.fileno())
        try:
            # Publish a completed file atomically without replacing a frozen
            # asset under readers. Repeating the same export is idempotent.
            os.link(temporary, path)
        except FileExistsError:
            existing = json.loads(path.read_text(encoding="utf-8"))
            _validate(existing)
            if existing != asset:
                raise FileExistsError(f"refusing to replace immutable tokenizer asset: {path}")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _validate(asset):
    if not isinstance(asset, dict) or set(asset) != {"payload_json", "sha256"}:
        raise ValueError("invalid tokenizer asset envelope")
    payload_json = asset["payload_json"]
    if not isinstance(payload_json, str):
        raise TypeError("tokenizer asset payload_json must be a string")
    payload = json.loads(payload_json)
    if not isinstance(payload, dict) or set(payload) != {
            "schema", "capabilities", "tokenizer_json", "defaults", "provenance"}:
        raise ValueError("invalid tokenizer asset payload")
    if payload["schema"] != _SCHEMA or payload["capabilities"] != ["encode", "decode"]:
        raise ValueError("unsupported tokenizer asset schema/capabilities")
    if asset["sha256"] != hashlib.sha256(payload_json.encode("utf-8")).hexdigest():
        raise ValueError("tokenizer asset digest mismatch")
    if not isinstance(payload["tokenizer_json"], str):
        raise TypeError("tokenizer asset JSON must be a string")
    defaults = payload["defaults"]
    if not isinstance(defaults, dict) or set(defaults) != {
            "add_special_tokens", "skip_special_tokens", "clean_up_tokenization_spaces", "cleanup_for_bpe"}:
        raise ValueError("invalid tokenizer asset defaults")
    if any(type(value) is not bool for value in defaults.values()):
        raise TypeError("tokenizer asset defaults must be boolean")
    if defaults["add_special_tokens"] is not True or defaults["skip_special_tokens"] is not False:
        raise ValueError("tokenizer asset has incompatible API defaults")
    if not isinstance(payload["provenance"], dict):
        raise TypeError("invalid tokenizer asset provenance")
    return payload


class FrozenTokenizer:
    """Thin constructor for the Rust-owned whole-span encode/decode codec."""

    def __new__(cls, asset):
        from omni_flow_preprocess_rust import FrozenTokenizer as NativeFrozenTokenizer
        return NativeFrozenTokenizer(_json(asset))

    @staticmethod
    def from_file(path, *, expected_source=None, expected_loader_options=None):
        from omni_flow_preprocess_rust import FrozenTokenizer as NativeFrozenTokenizer
        return NativeFrozenTokenizer.from_file(
            os.fspath(path),
            None if expected_source is None else str(Path(expected_source).expanduser().resolve()),
            None if expected_loader_options is None else _json(expected_loader_options),
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--revision")
    args = parser.parse_args(argv)
    started = time.perf_counter()
    from transformers import AutoTokenizer

    options = {"trust_remote_code": args.trust_remote_code}
    if args.revision is not None:
        options["revision"] = args.revision
    tokenizer = AutoTokenizer.from_pretrained(args.source, **options)
    asset = export_tokenizer_asset(tokenizer, source=args.source, loader_options=options)
    write_tokenizer_asset(args.output, asset)
    print(json.dumps({"output": str(Path(args.output).resolve()), "sha256": asset["sha256"],
                      "export_elapsed_ms": (time.perf_counter() - started) * 1000}))


if __name__ == "__main__":
    main()
