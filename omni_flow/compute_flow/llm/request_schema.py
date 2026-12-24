"""Engine-independent tensor field declaration parsing."""
from typing import Any, Dict, Iterable, MutableMapping, Optional

from omni_flow.compute_flow.llm.dtypes import dtype_map

_REQUEST_CACHE_MEMBER_KEYS = (
    "request_cache_input_names",
    "request_cache_output_names",
    "request_cache_server_output_names",
    "request_cache_sparse_input_names",
)


def _request_cache_entry_name(entry: Any) -> str:
    if isinstance(entry, (list, tuple)) and entry:
        return str(entry[0]).strip()
    return str(entry).split(",", 1)[0].strip()


def register_request_cache_param(
    request_cache_config: Dict[str, Any],
    name: str,
    dtype: str,
    dim: int,
    *,
    is_input: bool = False,
    is_output: bool = False,
    is_server_output: bool = False,
    is_sparse_input: bool = False,
) -> None:
    """Insert or replace one RequestCache layout entry and optional memberships."""

    entries = request_cache_config.setdefault("request_cache_name_dtype_dim", [])
    replacement = f"{name},{dtype},{int(dim)}"
    request_cache_config["request_cache_name_dtype_dim"] = [
        entry for entry in entries if _request_cache_entry_name(entry) != name
    ]
    request_cache_config["request_cache_name_dtype_dim"].append(replacement)

    for enabled, section in (
        (is_input or is_sparse_input, "request_cache_input_names"),
        (is_output or is_server_output, "request_cache_output_names"),
        (is_server_output, "request_cache_server_output_names"),
        (is_sparse_input, "request_cache_sparse_input_names"),
    ):
        if not enabled:
            continue
        members = request_cache_config.setdefault(section, [])
        if name not in members:
            members.append(name)


def remove_request_cache_param(request_cache_config: Dict[str, Any], name: str) -> None:
    """Remove one field from RequestCache layout and all membership lists."""

    if "request_cache_name_dtype_dim" in request_cache_config:
        request_cache_config["request_cache_name_dtype_dim"] = [
            entry
            for entry in request_cache_config.get("request_cache_name_dtype_dim", ())
            if _request_cache_entry_name(entry) != name
        ]
    for section in _REQUEST_CACHE_MEMBER_KEYS:
        if section in request_cache_config:
            request_cache_config[section] = [
                member
                for member in request_cache_config.get(section, ())
                if member != name
            ]


def parse_positive_int_param(
    params: MutableMapping[str, Any],
    key: str,
    default: Optional[int] = None,
    *,
    minimum: int = 1,
    allow_none: bool = False,
    pop: bool = True,
) -> Optional[int]:
    """Extract and validate an integer config scalar (supporting env-expanded strings)."""

    raw = params.pop(key, default) if pop else params.get(key, default)
    requirement = "a positive integer" if minimum == 1 else f"an integer >= {minimum}"
    if raw is None:
        if allow_none:
            return None
        raise ValueError(f"{key} must be {requirement}")
    if isinstance(raw, bool):
        raise ValueError(f"{key} must be {requirement}")
    if isinstance(raw, float):
        if not raw.is_integer():
            raise ValueError(f"{key} must be {requirement}")
        value = int(raw)
    elif isinstance(raw, int):
        value = raw
    elif isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            raise ValueError(f"{key} must be {requirement}")
        try:
            value = int(stripped)
        except ValueError as exc:
            raise ValueError(f"{key} must be {requirement}") from exc
    else:
        raise ValueError(f"{key} must be {requirement}")
    if value < minimum:
        raise ValueError(f"{key} must be {requirement}")
    return value


def native_dtype_name(dtype: Any) -> str:
    """Translate a torch dtype into the native Data Flow wire dtype string."""

    from omni_flow.data_flow.client.resources import _spec

    return _spec((1,), dtype)["dtype"]


def register_sglang_model_package(package: str, *, arch: Optional[str] = None) -> None:
    """Idempotently register an external SGLang model package when SGLang is active."""

    from omni_flow.compute_flow.llm.engine import select_llm_engine

    if select_llm_engine() != "sglang":
        return
    from sglang.srt.models.registry import ModelRegistry

    if arch is None or arch not in ModelRegistry.get_supported_archs():
        ModelRegistry.register(package, overwrite=True)


def build_companion_outputs(
    all_cache_info: Iterable[Any], names: Iterable[str]
) -> list[Dict[str, Any]]:
    """Build native prompt-hook companion output descriptors from cache info."""

    declared = {name: (dtype, int(width)) for name, dtype, width in all_cache_info}
    return [
        dict(
            name=name,
            dtype=native_dtype_name(declared[name][0]),
            post_shape=[declared[name][1]],
        )
        for name in names
    ]


def parse_cache_name_dtype_dim(declarations):
    """Parse ``request_cache_name_dtype_dim`` entries into ``(name, torch_dtype, dim)``.

    Accepts either ``"name,dtype,dim"`` strings or 3-element ``(name, dtype, dim)``
    sequences. Shared by LlmBackend, SGLang RequestCache, and TokenSpeed RequestCache.
    """
    if not isinstance(declarations, (list, tuple)):
        raise ValueError("request_cache_name_dtype_dim must be a list or tuple")
    result = []
    for declaration in declarations:
        if isinstance(declaration, (list, tuple)):
            fields = list(declaration)
        else:
            fields = str(declaration).split(",")
        if len(fields) != 3:
            raise ValueError("request tensor declaration must contain name,dtype,width")
        name, dtype_str, raw_width = (str(part).strip() for part in fields)
        if not name or not dtype_str:
            raise ValueError("request-cache field name and dtype must not be empty")
        try:
            width = int(raw_width)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"request-cache field {name!r} has invalid dim {raw_width!r}") from exc
        if width <= 0:
            raise ValueError(f"request-cache field {name!r} has non-positive dim {width}")
        normalized_dtype = dtype_str.lower().removeprefix("torch.")
        result.append((name, dtype_map(normalized_dtype), width))
    return result


def resolve_request_cache_placeholders(
    request_cache_config: Dict[str, Any],
    *,
    model_hidden_size: int,
    model_dtype: str,
    align_embedding_width: bool = False,
) -> None:
    """Resolve generic checkpoint-derived placeholders in ``request_cache_name_dtype_dim``.

    Supports ``${OMNI_FLOW_MODEL_HIDDEN_SIZE}`` and ``${OMNI_FLOW_MODEL_DTYPE}``
    without model-specific subclasses reimplementing string substitution.
    When ``align_embedding_width`` is True, also aligns ``input_embs``
    width to the checkpoint-derived ``model_hidden_size``.
    """
    entries = request_cache_config.get("request_cache_name_dtype_dim")
    if not isinstance(entries, list):
        return
    hidden_text = str(int(model_hidden_size))
    dtype_text = str(model_dtype).lower().removeprefix("torch.")
    resolved = []
    for entry in entries:
        if isinstance(entry, str):
            entry = (
                entry.replace("${OMNI_FLOW_MODEL_HIDDEN_SIZE}", hidden_text)
                .replace("${OMNI_FLOW_MODEL_DTYPE}", dtype_text)
            )
            if align_embedding_width:
                parts = [part.strip() for part in entry.split(",")]
                if len(parts) == 3 and parts[0] == "input_embs":
                    parts[2] = hidden_text
                    entry = ",".join(parts)
        resolved.append(entry)
    request_cache_config["request_cache_name_dtype_dim"] = resolved


def merge_decode_graph_schema(model_fields, request_config, *, embedding_width, embedding_dtype):
    """Merge explicitly declared tensor-only model inputs with configured IO.

    The caller promises its decode forward does not read Python request state.
    Unconfigured per-request fields remain dynamic and select eager execution.
    """
    defaults = request_config.get('request_cache_input_defaults', {})
    schema = {name: (shape, dtype, tail[0] if tail else defaults.get(name, 0))
              for name, (shape, dtype, *tail) in model_fields.items()}
    declared = {name: (width, dtype) for name, dtype, width in
                parse_cache_name_dtype_dim(request_config.get('request_cache_name_dtype_dim', []))}
    for name in request_config.get('request_cache_input_names', []):
        if name not in declared:
            raise ValueError(f'graph input {name} has no tensor declaration')
        width, dtype = declared[name]
        if width <= 0:
            raise ValueError('graph input width must be positive')
        if name in schema and schema[name][:2] != (width, dtype):
            raise ValueError(f'graph input {name} conflicts with model geometry')
        # Match the input builder: model defaults override configured defaults.
        has_model_default = name in model_fields and len(model_fields[name]) == 3
        padding = schema[name][2] if has_model_default else defaults.get(name, 0)
        schema[name] = (width, dtype, padding)
    if set(defaults) - set(schema):
        raise ValueError('graph input defaults require a declared tensor field')
    if 'input_embs' in schema:
        schema['__input_embeddings'] = (embedding_width, embedding_dtype, 0)
    return schema


def scalar_row_view(value, post_shape):
    """Project a declared scalar row without copying or changing dtype.

    A rank-one row stream and an explicit width-one stream represent the same
    scalar sequence. No other trailing geometry is normalized.
    """
    return value.unsqueeze(-1) if value.ndim == 1 and tuple(post_shape) == (1,) else value


def declare_transport_token_input(config):
    """Declare the token rows that shared RequestCache transport always sends.

    Parameter-buffer requests carry joined int32 token IDs even without a
    history store. Expose that same ABI at startup so capture and live input
    builders agree. This does not declare output storage or feedback.
    """
    if not (config.get('request_cache_input_names') or config.get('request_cache_output_names')):
        return
    from omni_flow.data_flow.client.sequence.identity import SEQUENCE_INPUT_IDS_KEY
    from omni_flow.data_flow.client.sequence.identity import SEQUENCE_INPUT_HASH_IDS_KEY
    import torch
    declarations = config.setdefault('request_cache_name_dtype_dim', [])
    found = [item for item in parse_cache_name_dtype_dim(declarations) if item[0] == SEQUENCE_INPUT_IDS_KEY]
    if len(found) > 1 or (found and found[0][1:] != (torch.int32, 1)):
        raise ValueError('transport token input requires one int32 scalar per row')
    if not found:
        declarations.append(f'{SEQUENCE_INPUT_IDS_KEY},int32,1')
    # Identity-only output storage is authored from native sampled tokens.
    # It does not require a duplicate typed input or feedback graph buffer.
    if (not config.get('request_cache_input_names') and
            set(config.get('request_cache_output_names', ())) <=
            {SEQUENCE_INPUT_IDS_KEY, SEQUENCE_INPUT_HASH_IDS_KEY}):
        return
    names = config.setdefault('request_cache_input_names', [])
    if SEQUENCE_INPUT_IDS_KEY not in names:
        names.append(SEQUENCE_INPUT_IDS_KEY)
