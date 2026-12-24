"""Entry parser lifecycle and dispatch, independent of generation workers."""
from __future__ import annotations

import importlib
import json
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from omni_flow.utils.config_utils import resolve_role_config_with_extends

from .tokenizer import initialize_preprocessing
from .assets import RequestAssets


@dataclass(frozen=True)
class RequestModelOptions:
    model_path: str
    tokenizer_path: str
    tokenizer_mode: str = "auto"
    trust_remote_code: bool = False
    revision: str | None = None
    tokenizer_revision: str | None = None


def _config_namespace(value):
    if isinstance(value, dict):
        return SimpleNamespace(**{key: _config_namespace(item) for key, item in value.items()})
    if isinstance(value, list):
        return [_config_namespace(item) for item in value]
    return value


def _read_model_config(path: str, revision: str | None, filename: str = "config.json"):
    config_path = Path(path) / filename
    if not config_path.is_file() and not Path(filename).is_absolute():
        from huggingface_hub import hf_hub_download

        config_path = Path(hf_hub_download(path, filename, revision=revision))
    return json.loads(config_path.read_text(encoding="utf-8"))


class RequestParser(RequestAssets):
    """A parser owns CPU tokenizer state and borrows Entry's transport resources.

    No Role/Engine constructor is called. Model hooks initialize only their
    request assets; history, KV, encoder fan-in and accelerator assembly remain
    on the generation worker. Configuration is copied before hooks consume it.
    """

    compute_device = "cpu"
    requires_tokenizer = True

    def __init__(self, host, config, *, tokenizer=None, model_config=None, direct_tokenization=False):
        from omni_flow.compute_flow.llm.backends.sglang.runtime import select_bundled_sglang_path

        select_bundled_sglang_path()
        self._direct_tokenization = direct_tokenization
        self.host = host
        self.config = deepcopy(config)
        self.backend_params = self.config.get("backend_params", {})
        params = self.backend_params
        model_path = str(params.get("model_path") or "")
        self.request_model_options = RequestModelOptions(
            model_path=model_path,
            tokenizer_path=str(params.get("tokenizer_path") or model_path),
            tokenizer_mode=str(params.get("tokenizer_mode") or "auto"),
            trust_remote_code="trust_remote_code" in params and params["trust_remote_code"] is not False,
            revision=params.get("revision"),
            tokenizer_revision=params.get("tokenizer_revision"),
        )
        if model_config is None:
            # Match the engine's explicit config source before applying JSON
            # overrides; checkpoint directories may omit modality token IDs.
            config_file = (params.get("decrypted_config_file") or "").strip() or "config.json"
            model_config = (_read_model_config(model_path, params.get("revision"), config_file)
                            if model_path else {})
        self.model_config = deepcopy(model_config)
        overrides = params.get("json_model_override_args") or {}
        if isinstance(overrides, str):
            overrides = json.loads(overrides)
        self.model_config.update(overrides)
        self.request_hf_config = _config_namespace(self.model_config)
        self.tokenizer = tokenizer
        self.initialize_request_assets()

    @property
    def _runtime(self):
        return getattr(self.host, "_runtime", None)

    @property
    def max_running_requests(self):
        return getattr(self.host, "max_running_requests", 64)

    @property
    def memory_manager(self):
        return self.host.memory_manager

    @property
    def _timeline(self):
        return self.host._timeline

    def initialize_request_assets(self):
        """Model hook: load request-only assets, never an inference engine."""

    def _get_tokenizer(self):
        if getattr(self, "tokenizer", None) is None and self.requires_tokenizer:
            from omni_flow.compute_flow.entry.output_codec import _resolve_get_tokenizer
            get_tokenizer = _resolve_get_tokenizer()

            options = getattr(self, "request_model_options", None)
            if options is None:
                return super()._get_tokenizer()
            if not options.tokenizer_path:
                raise ValueError("Entry request parser requires backend_params.model_path/tokenizer_path")
            self.tokenizer = get_tokenizer(
                options.tokenizer_path,
                tokenizer_mode=options.tokenizer_mode,
                trust_remote_code=options.trust_remote_code,
                tokenizer_revision=options.tokenizer_revision or options.revision,
            )
        return super()._get_tokenizer()

    def close(self):
        from .tokenizer import NativeRequestTokenizer

        seen = set()
        for value in [*vars(self).values(), *getattr(self, "_native_request_tokenizers", {}).values()]:
            if isinstance(value, NativeRequestTokenizer) and id(value) not in seen:
                seen.add(id(value))
                value.close()


def _parser_spec(config):
    parser = config.get("request_parser")
    if not isinstance(parser, dict) or not parser.get("class") or not parser.get("source_role"):
        raise ValueError("entry.parse_request requires request_parser.class and request_parser.source_role")
    return str(parser["class"]), str(parser["source_role"])


@dataclass(frozen=True)
class ParserDefinition:
    class_path: str
    source_role: str
    config: dict
    flatten_inputs: bool = False

    @property
    def key(self):
        return self.class_path, self.source_role


def initialize_entry_parsers(entry):
    """Export immutable parser assets and bind native forwards before readiness."""
    settings = entry.config.get("preprocess") or {}
    if isinstance(settings.get("processes", 0), bool) or settings.get("processes", 0) != 0:
        raise ValueError("native graph request parsing uses Rust workers; preprocess.processes must be zero")
    entry._close_request_parsers()
    entry._request_parsers = {}
    configs = [plan.config_for(node) for plan in entry.plans.values()
               for node in plan.interface_nodes
               if node == f"{entry.name}.interface.parse_request"]
    if not configs:
        return
    if any(not config.get("request_parser", {}).get("implementation") for config in configs):
        raise ValueError("entry.parse_request requires an explicit Rust implementation")
    for config in configs:
        entry._request_parser_for(config)
    entry._inline_request_parsers = {}
    try:
        for definition in entry._request_parsers.values():
            module, name = definition.class_path.rsplit(".", 1)
            parser = getattr(importlib.import_module(module), name)(entry, definition.config)
            entry._inline_request_parsers[definition.key] = parser
            initialize_preprocessing(parser)
        from .native_graph import bind_request_parser
        bind_request_parser(entry)
    except BaseException:
        entry._close_request_parsers()
        raise


class EntryRequestParsingMixin:
    def _request_parser_for(self, graph_config):
        spec = _parser_spec(graph_config)
        definitions = self._request_parsers
        if spec not in definitions:
            parser_path, source_role = spec
            module_name, class_name = parser_path.rsplit(".", 1)
            parser_class = getattr(importlib.import_module(module_name), class_name)
            if not isinstance(parser_class, type) or not issubclass(parser_class, RequestParser):
                raise TypeError(f"{parser_path} must derive from Entry RequestParser")
            if source_role not in self.global_config:
                raise ValueError(f"Entry parser source role {source_role!r} is absent from global_config")
            config = deepcopy(resolve_role_config_with_extends(source_role, self.global_config))
            settings = dict(self.config.get("preprocess") or {})
            settings.pop("processes", None)
            settings.pop("startup_timeout_s", None)
            config["preprocess"] = {
                **(config.get("preprocess") or {}),
                **settings,
            }
            definitions[spec] = ParserDefinition(
                parser_path, source_role, config,
                flatten_inputs=bool(getattr(parser_class, "flatten_inputs", False)),
            )
        return definitions[spec]

    async def parse_request(self, meta, input_params):
        """Startup marker; graph execution must resolve its typed Rust binding."""
        raise RuntimeError("parse_request is a native graph interface; use graph_call")

    parse_request._omni_initialize = initialize_entry_parsers

    async def _stop_backend_before_infrastructure(self):
        await self._call_forward(self._close_request_parsers)
        await super()._stop_backend_before_infrastructure()

    def _close_request_parsers(self):
        for parser in getattr(self, "_inline_request_parsers", {}).values():
            parser.close()
        self._inline_request_parsers = {}
