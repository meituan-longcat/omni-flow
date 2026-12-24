"""Startup bindings for the shared Rust output codec owner.

Examples declare wire semantics in OUTPUT_PROTOCOLS. No model-name inference or
Python decoding state is kept here; each graph invocation owns a native cursor.
"""
from pathlib import Path
import logging
import os

_logger = logging.getLogger(__name__)


def _resolve_get_tokenizer():
    """Resolve a tokenizer loader without coupling isolated workers to another engine."""
    import importlib
    try:
        return importlib.import_module('sglang.srt.hf_transformers.tokenizer').get_tokenizer
    except ModuleNotFoundError:
        pass
    from transformers import AutoTokenizer
    return lambda path, tokenizer_mode='auto', trust_remote_code=False, revision=None, tokenizer_revision=None, **kw: (
        AutoTokenizer.from_pretrained(
            path, trust_remote_code=trust_remote_code, revision=tokenizer_revision or revision,
        )
    )


def output_protocols(entry):
    declared = dict(getattr(entry, 'OUTPUT_PROTOCOLS', {}) or {})
    declared.update(getattr(entry, 'config', {}).get('output_protocols') or {})
    return declared


def _parser_tokenizer(entry, graph_name):
    from .preprocess.runtime import _parser_spec
    from .preprocess.tokenizer import NativeRequestTokenizer
    plan = entry.plans[entry._name_to_gid[graph_name]]
    node = f'{entry.name}.interface.parse_request'
    if node not in plan.interface_nodes:
        raise ValueError(f'output codec graph {graph_name!r} has no Entry request parser; declare tokenizer source')
    spec = _parser_spec(plan.config_for(node))
    parser = getattr(entry, '_inline_request_parsers', {}).get(spec)
    if parser is not None and isinstance(parser.tokenizer, NativeRequestTokenizer):
        return _asset(parser.tokenizer)
    # A subprocess parser cannot export a Rust object across its process. Load
    # the same immutable startup asset from its declared source configuration.
    definition = entry._request_parsers.get(spec)
    if definition is None:
        raise ValueError('output codec requires an initialized request parser')
    return _source_tokenizer(definition.config)


def source_decoder_asset(config, *, required=True):
    """Freeze the effective tokenizer's decoder once at component startup.

    Entry and native text termination consume this same export contract, including
    added tokens and tokenizer-library normalization. A token-only backend may
    declare the capability unavailable; literal-stop requests then fail natively.
    """
    declared = config.get('native_decoder_asset')
    if declared is not None:
        # An explicit decoder-only capability does not claim that this asset
        # reproduces a custom tokenizer's encoder or request template.
        if not isinstance(declared, dict) or set(declared) != {'tokenizer_json_path', 'eos_token_ids'}:
            raise ValueError('native_decoder_asset requires tokenizer_json_path and eos_token_ids')
        from tokenizers import Tokenizer
        value = Path(declared['tokenizer_json_path']).read_text(encoding='utf-8')
        decoder = Tokenizer.from_str(value)
        eos = declared['eos_token_ids']
        if not isinstance(eos, list) or any(type(token) is not int or not 0 <= token <= 0xffffffff
                or decoder.id_to_token(token) is None for token in eos) or len(set(eos)) != len(eos):
            raise ValueError('native decoder EOS IDs must be unique vocabulary token IDs')
        return {'tokenizer_json': value, 'eos_token_ids': list(eos)}
    get_tokenizer = _resolve_get_tokenizer()
    from .preprocess.tokenizer import NativeRequestTokenizer
    params = config.get('backend_params') or {}
    path = params.get('tokenizer_path') or params.get('model_path')
    if not path:
        if required:
            raise ValueError('output codec source requires tokenizer_path/model_path')
        _logger.warning('Native literal-stop decoder capability unavailable: tokenizer_path/model_path is not configured; '
                        'requests with string stops will fail explicitly')
        return None
    try:
        tokenizer = get_tokenizer(path, tokenizer_mode=params.get('tokenizer_mode', 'auto'),
            trust_remote_code=params.get('trust_remote_code') is not False if 'trust_remote_code' in params else False,
            revision=params.get('tokenizer_revision') or params.get('revision'))
        return _asset(NativeRequestTokenizer(tokenizer))
    except (TypeError, ValueError, OSError) as error:
        if required:
            raise
        _logger.warning("Native literal-stop decoder capability unavailable for %s (%s): %s; "
                        "requests with string stops will fail explicitly", path, type(error).__name__, error)
        return None


def _source_tokenizer(config):
    return source_decoder_asset(config)


def _asset(tokenizer):
    eos = getattr(tokenizer, 'eos_token_id', None)
    eos = eos if isinstance(eos, (list, tuple)) else ([] if eos is None else [eos])
    return {'tokenizer_json': tokenizer.export_native_decoder(), 'eos_token_ids': list(eos)}


def bind_output_codecs(entry):
    from omni_flow.utils.config_utils import resolve_role_config_with_extends
    result = {}
    declarations = output_protocols(entry)
    if declarations:
        missing = set(entry._name_to_gid) - declarations.keys()
        if missing:
            raise ValueError(f'Entry has undeclared output protocols: {sorted(missing)}')
    for name in entry._name_to_gid:
        declaration = declarations.get(name)
        if declaration is None:
            continue
        kind = declaration.get('kind')
        if kind not in {'tokens', 'media', 'text'}:
            raise ValueError(f'unsupported output protocol kind: {kind!r}')
        result_option = graph_result_options(entry, name)
        if kind != 'tokens' or (result_option is not None and not result_option['decode_text']):
            result[name] = []
            continue
        channels = declaration.get('channels') or [{'request_parser': True}]
        bound = []
        parser_snapshot = None
        for channel in channels:
            config = dict(channel)
            source = config.pop('source_role', None)
            from_parser = config.pop('request_parser', False)
            filename = config.pop('tokenizer_file', None)
            if sum((bool(from_parser), source is not None, filename is not None, 'tokenizer_json' in config)) != 1:
                raise ValueError('output codec requires exactly one tokenizer source')
            if from_parser:
                if from_parser is not True:
                    raise TypeError('output codec request_parser must be true')
                if parser_snapshot is None:
                    parser_snapshot = _parser_tokenizer(entry, name)
                config.update(parser_snapshot)
            elif source is not None:
                config.update(_source_tokenizer(resolve_role_config_with_extends(source, entry.global_config)))
            elif filename is not None:
                config['tokenizer_json'] = Path(filename).read_text(encoding='utf-8')
            config.setdefault('skip_special_tokens', declaration.get('skip_special_tokens', True))
            bound.append(config)
        result[name] = bound
    # Explicit assets remain supported for external applications without an example.
    result.update(entry.config.get('output_codecs') or {})
    return result


def initialize_output_codecs(entry):
    entry._output_codec_configs = bind_output_codecs(entry)
    for name, plan in getattr(entry, '_origin_plans', {}).items():
        bind_graph_result(entry, name, plan)


def _entry_tool_parse_failure_mode(entry):
    resolver = getattr(entry, 'tool_parse_failure_mode', None)
    if callable(resolver):
        return resolver()
    mode = (getattr(entry, 'config', None) or {}).get(
        'tool_parse_failure_mode',
        getattr(entry, 'TOOL_PARSE_FAILURE_MODE', 'error'),
    )
    if mode not in ('error', 'fallback_text'):
        raise ValueError(
            f"tool_parse_failure_mode must be 'error' or 'fallback_text', got {mode!r}"
        )
    return mode


def graph_chat_options(entry):
    default_mode = _entry_tool_parse_failure_mode(entry)
    return {name: {'tool_parse_failure_mode': default_mode,
                   **{key: spec[key] for key in ('tool_protocol', 'tool_parse_failure_mode', 'reasoning_tags', 'initial_in_reasoning', 'dynamic_initial_in_reasoning', 'reasoning_exit_markers') if key in spec},
                   'preformatted': graph_result_enabled(entry, name)}
            for name, spec in output_protocols(entry).items()}


def graph_result_options(entry, name):
    """Token output declarations enable conversion unless explicitly disabled."""
    declarations = dict(getattr(entry, 'GRAPH_RESULTS', {}) or {})
    declarations.update(entry.config.get('graph_results') or {})
    option = declarations.get(name)
    if option is None:
        spec = output_protocols(entry).get(name)
        if spec is None:
            return None
        option = {'decode_text': spec['kind'] == 'tokens'}
    if not isinstance(option, dict) or type(option.get('decode_text')) is not bool:
        raise ValueError('graph_results entries require boolean decode_text')
    unknown = set(option) - {'decode_text', 'reasoning_tags', 'initial_in_reasoning', 'dynamic_initial_in_reasoning', 'reasoning_exit_markers', 'tool_protocol', 'tool_parse_failure_mode', 'terminal_fields'}
    if unknown:
        raise ValueError(f'unknown graph result options: {sorted(unknown)}')
    spec = output_protocols(entry).get(name, {})
    merged = {
        'tool_parse_failure_mode': _entry_tool_parse_failure_mode(entry),
        **{key: spec[key] for key in ('reasoning_tags', 'initial_in_reasoning', 'dynamic_initial_in_reasoning', 'reasoning_exit_markers', 'tool_protocol', 'tool_parse_failure_mode', 'terminal_fields') if key in spec},
        **option,
    }
    if merged['tool_parse_failure_mode'] not in ('error', 'fallback_text'):
        raise ValueError(
            f"tool_parse_failure_mode must be 'error' or 'fallback_text', got {merged['tool_parse_failure_mode']!r}"
        )
    return merged


def bind_graph_result(entry, name, plan):
    option = graph_result_options(entry, name)
    if option is None:
        return
    bound = entry.__dict__.setdefault('_bound_graph_result_plans', {})
    if bound.get(name) is plan:
        return
    if not hasattr(entry, '_output_codec_configs'):
        return  # Assets are initialized before external ingress opens.
    configs = entry._output_codec_configs.get(name, [])
    if isinstance(configs, dict):
        configs = [configs]
    factory = getattr(entry.memory_manager, 'native_output_service', None)
    plan.configure_result(dict(option, codecs=configs), native_output=factory() if callable(factory) else None)
    bound[name] = plan


def graph_result_enabled(entry, name):
    return bool((graph_result_options(entry, name) or {}).get('decode_text'))


def http_output_codecs(entry):
    return {name:config for name,config in getattr(entry, '_output_codec_configs', {}).items()
            if graph_result_options(entry, name) is None}


def graph_result_bound(entry, name):
    option = graph_result_options(entry, name) or {}
    return bool(option.get('decode_text') or option.get('terminal_fields'))
