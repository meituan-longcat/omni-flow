"""Startup-only binding of explicit native Entry graph implementations."""
from .assets import RequestAssets, _template_content_format
from .tokenizer import NativeRequestTokenizer

_DEFAULT_RUNTIME_HOOKS = (
    "_parse_request",
    "_parse_request_item",
    "_messages_to_prompt_ids",
    "_messages_to_prompt_ids_steps",
    "_canonicalize_sampling_params",
    "_emit_parsed_request_frames",
    "_resolve_runs_segments",
    "_frame0_extra_fields",
    "_parse_request_steps",
    "_assemble_run_frame",
    "_emit_modality_payload_fields",
    "_assemble_composite_frame",
)
_DEFAULT_TEXT_PARSER_EXTRA_HOOKS = (
    "_resolve_modality_token_ids",
    "_resolve_token_id_by_name",
)


def bind_request_parser(entry):
    node = f"{entry.name}.interface.parse_request"
    rows = [(gid, plan.config_for(node)) for gid, plan in entry.plans.items()
            if node in plan.interface_nodes]
    requested = [(gid, config) for gid, config in rows
                 if config.get("request_parser", {}).get("implementation")]
    if not requested:
        return
    if len(requested) != len(rows):
        raise ValueError("one parse_request interface cannot mix native and Python implementations")
    if any(not config.get("join_mode") for _, config in requested):
        raise ValueError("native request parsing requires join_mode")
    # Each compiled graph already owns a native engine and forward registry.
    # Freeze its declared implementation/assets at startup; requests do not
    # dispatch through Python or infer a policy from graph/model identity.
    bindings, configured = {}, {}
    for gid, config in requested:
        definition = entry._request_parser_for(config)
        implementation = config["request_parser"]["implementation"]
        dense = config.get("request_parser", {}).get("random_dense_input")
        if dense is not None and implementation != "entry.parse_text_request":
            raise ValueError("random_dense_input requires the native text parser binding")
        import json
        # Startup-only binding identity; request runtime never calls Python.
        dense_key = json.dumps(dense, sort_keys=True, separators=(",", ":"))
        key = (definition.key, implementation, dense_key)
        if key not in bindings:
            parser = entry._inline_request_parsers[definition.key]
            bindings[key] = _bind_parser(entry, parser, implementation, random_dense_input=dense)
        configured[(gid, node)] = bindings[key]
    # Validate every binding before replacing any startup route.
    for key in list(entry._engine_forward_fns):
        if isinstance(key, tuple) and len(key) == 2 and key[1] == node:
            del entry._engine_forward_fns[key]
    entry._engine_forward_fns.update(configured)
    if len(bindings) == 1:
        binding = next(iter(bindings.values()))
        entry._engine_forward_fns[node] = binding
        entry._forward_fns[node] = binding
    else:
        entry._engine_forward_fns.pop(node, None)
        entry._forward_fns.pop(node, None)
    entry._forward_legacy[node] = False


def _bind_parser(entry, parser, implementation, *, random_dense_input=None):
    if implementation not in {"entry.parse_text_request", "entry.parse_multimodal_request"}:
        configure = getattr(parser, "native_graph_config", None)
        if not callable(configure):
            raise TypeError("native request adapter requires explicit startup configuration")
        name, options = configure()
        if name != implementation:
            raise ValueError("native request implementation does not match parser binding")
        services = getattr(parser, "native_request_services", None)
        services = services(entry) if callable(services) else {}
        binding = entry.bind_rust_implementation(name, options, **services)
        return binding
    # An explicit native binding must never silently bypass business hooks.
    require_default_runtime_hooks(
        parser,
        extra=_DEFAULT_TEXT_PARSER_EXTRA_HOOKS,
        error_prefix="native text request parser",
        error_suffix="; bind an example native adapter",
    )
    config = tokenizer_config(parser)
    if implementation == "entry.parse_multimodal_request":
        if parser._COMPOSITE_MODALITIES:
            raise TypeError("native request adapter requires explicit composite layout policy")
        config = {"tokenizer": config, "modality_tokens": {
            kind: sorted(ids) for kind, ids in parser._resolve_modality_token_ids().items()}}
    if random_dense_input is not None:
        if implementation != "entry.parse_text_request":
            raise ValueError("random_dense_input requires the native text parser binding")
        from copy import deepcopy
        config["random_dense_input"] = deepcopy(random_dense_input)
    binding = entry.bind_rust_implementation(implementation, config)
    return binding


def tokenizer_config(parser, *, require_template=True):
    """Export immutable tokenizer assets for any native request policy."""
    tokenizer = parser._get_tokenizer()
    if not isinstance(tokenizer, NativeRequestTokenizer) or tokenizer._template_mode != "rust":
        raise TypeError("native text request parsing requires a native Rust template tokenizer")
    templates = tokenizer.chat_template
    if isinstance(templates, str):
        formats = {"chat": _template_content_format(templates)}
        template, named = templates, {}
    elif isinstance(templates, dict):
        formats = {name: _template_content_format(value) for name, value in templates.items()}
        template, named = None, templates
    elif require_template:
        raise ValueError("native text request parsing requires an explicit chat template")
    else:
        template, named, formats = None, {}, {}
    return {
        "tokenizer_json": tokenizer._json, "chat_template": template,
        "chat_templates": named, "special_tokens": tokenizer._special_tokens,
        "content_formats": formats,
    }


def require_default_runtime_hooks(
    parser,
    *,
    extra=(),
    error_prefix="native request parser",
    error_suffix="",
):
    """Fail startup if an actual Python override would be bypassed by Rust."""
    for name in (*_DEFAULT_RUNTIME_HOOKS, *extra):
        actual = getattr(parser, name, None)
        if getattr(actual, "__func__", actual) is not getattr(RequestAssets, name, None):
            raise TypeError(f"{error_prefix} cannot bypass custom {name}{error_suffix}")
