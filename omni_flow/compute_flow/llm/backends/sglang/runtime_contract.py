"""Engine capability validation; shared import bootstrap stays under utils."""
import importlib
import os
from typing import Any, Dict, Iterable, Sequence, Tuple

from omni_flow.compute_flow.llm.backends.sglang.runtime import (
    REQUEST_CACHE_CLASS_ENV, REQUEST_CACHE_MODULE_ENV, REQUEST_CACHE_SHIM,
    SglangBootstrapState, loaded_sglang_origin_conflicts,
    validate_sglang_import_origins,
)


def _missing_callables(target: Any, names: Iterable[str]) -> Tuple[str, ...]:
    return tuple(
        sorted(name for name in set(names) if not callable(getattr(target, name, None)))
    )


def validate_sglang_runtime_contract(
    state: SglangBootstrapState,
    *,
    server_args: Any,
    engine_cls: Any,
    require_request_cache: bool,
    require_external_kv: bool,
    require_external_forward: bool = False,
    required_request_cache_methods: Sequence[str] = (),
) -> Dict[str, str]:
    """Validate enabled Omni capabilities immediately before ``Engine``.

    The request-cache adapter and SGLang memory-pool module are imported only
    when the corresponding capability is enabled.  This keeps history/KV-free
    roles on the normal lightweight SGLang path.
    """

    server_args_cls = (
        server_args if isinstance(server_args, type) else type(server_args)
    )
    origins = validate_sglang_import_origins(
        state,
        server_args_cls=server_args_cls,
        engine_cls=engine_cls,
    )
    if not isinstance(server_args, type):
        from sglang.srt.integration.request_bridge import validate_request_bridge_args
        validate_request_bridge_args(server_args)

    required_fields = set()
    if require_request_cache:
        required_fields.update({"enable_request_cache", "request_cache_config"})
    if require_external_kv:
        required_fields.update({"enable_request_cache", "enable_omni_kv_cache"})
    if require_external_forward:
        required_fields.update({"enable_request_cache", "enable_omni_kv_cache"})
    # .21 ServerArgs is msgspec-backed; dataclass reflection reports no fields.
    declared_fields = set(getattr(server_args_cls, "__struct_fields__", ()))
    declared_fields.update(getattr(server_args_cls, "__dataclass_fields__", {}))
    missing_fields = sorted(required_fields - declared_fields)

    missing_symbols = []
    selection_errors = []
    needs_adapter = bool(
        require_request_cache
        or require_external_kv
        or require_external_forward
        or bool(os.environ.get("OMNI_FLOW_KV_CAPACITY_GROUPS"))
    )
    if needs_adapter:
        selected_module = os.environ.get(REQUEST_CACHE_MODULE_ENV, "")
        selected_class = os.environ.get(REQUEST_CACHE_CLASS_ENV, "RequestCache")
        if (selected_module, selected_class) != (
            state.request_cache_module,
            state.request_cache_class,
        ):
            selection_errors.append(
                "environment selects "
                f"{selected_module or '<none>'}.{selected_class or '<none>'}"
            )

        try:
            adapter_module = importlib.import_module(state.request_cache_module)
            adapter_class = getattr(adapter_module, state.request_cache_class)
            origins["request_cache_adapter"] = (
                getattr(adapter_module, "__file__", None) or "<unknown>"
            )
        except Exception as exc:
            raise RuntimeError(
                "incompatible SGLang RequestCache adapter: failed to import "
                f"{state.request_cache_module}.{state.request_cache_class}"
            ) from exc

        adapter_methods = {"get_instance", "has_instance"}
        adapter_methods.update(required_request_cache_methods)
        if require_request_cache or require_external_kv or require_external_forward:
            adapter_methods.add("create_scheduler_bridge")
        if os.environ.get("OMNI_FLOW_KV_CAPACITY_GROUPS"):
            adapter_methods.add("kv_pool_barrier")
            adapter_methods.add("negotiate_device_kv_capacity")
        if require_external_kv:
            adapter_methods.update(
                {
                    "alloc_global_params",
                    "free_global_params",
                    "kv_pool_barrier",
                    "negotiate_global_params_page_count",
                }
            )
        if require_external_forward:
            adapter_methods.add("register_scheduler_endpoints")
            if not (
                require_request_cache
                or require_external_kv
                or bool(getattr(server_args, "enable_request_cache", False))
                or bool(getattr(server_args, "enable_omni_kv_cache", False))
            ):
                selection_errors.append(
                    "external forward requires enable_request_cache or "
                    "enable_omni_kv_cache"
                )
        missing_symbols.extend(
            f"RequestCache.{name}"
            for name in _missing_callables(adapter_class, adapter_methods)
        )

        # This shim freezes RequestCache at module import time.  Checking the
        # env alone would miss a selector changed after the first import.
        shim = importlib.import_module(REQUEST_CACHE_SHIM)
        origins["request_cache_shim"] = getattr(shim, "__file__", None) or "<unknown>"
        cached_class = getattr(shim, "RequestCache", None)
        if cached_class is not adapter_class:
            cached_identity = (
                f"{getattr(cached_class, '__module__', '<none>')}."
                f"{getattr(cached_class, '__name__', '<none>')}"
                if cached_class is not None
                else "<none>"
            )
            selection_errors.append(f"{REQUEST_CACHE_SHIM} cached {cached_identity}")

        if require_external_kv:
            try:
                memory_pool = importlib.import_module(
                    "sglang.srt.integration.external_pool"
                )
            except Exception as exc:
                raise RuntimeError(
                    "incompatible SGLang external KV runtime: failed to "
                    "import sglang.srt.integration.external_pool"
                ) from exc
            origins["memory_pool"] = (
                getattr(memory_pool, "__file__", None) or "<unknown>"
            )
            if not callable(
                getattr(
                    memory_pool,
                    "initialized_external_cache",
                    None,
                )
            ):
                missing_symbols.append(
                    "external_pool.initialized_external_cache"
                )

        post_import_conflicts = loaded_sglang_origin_conflicts(
            state.bundled_python_path
        )
        if post_import_conflicts:
            selection_errors.append(
                f"mixed SGLang modules loaded during validation: "
                f"{post_import_conflicts}"
            )

    if missing_fields or missing_symbols or selection_errors:
        raise RuntimeError(
            "incompatible SGLang runtime for enabled Omni capabilities: "
            f"request_cache={bool(require_request_cache)}, "
            f"external_kv={bool(require_external_kv)}, "
            f"external_forward={bool(require_external_forward)}, "
            f"missing ServerArgs fields={missing_fields}, "
            f"missing symbols={sorted(missing_symbols)}, "
            f"selection errors={selection_errors}, origins={origins}, "
            f"expected bundled tree at {state.bundled_python_path!r}"
        )
    return origins
