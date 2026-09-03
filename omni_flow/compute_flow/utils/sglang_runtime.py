# SPDX-License-Identifier: Apache-2.0
"""Early bootstrap and capability checks for the patched SGLang runtime.

This module deliberately imports only the Python standard library.  Callers
must be able to import it before *any* :mod:`sglang` module: changing
``sys.path`` after SGLang has been loaded can create a process containing a
mixture of the bundled and system installations.

Bootstrap and capability validation are separate on purpose.  Importing an
adapter module should establish deterministic import paths, but it must not
pull in SGLang's memory-pool stack when the role does not use external KV.
The role validates only its enabled capabilities immediately before creating
an Engine.
"""

from __future__ import annotations

import importlib
import inspect
import os
import sys
from dataclasses import dataclass
from types import ModuleType
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple


REQUEST_CACHE_MODULE_ENV = "REQUEST_CACHE_MODULE_PATH"
REQUEST_CACHE_CLASS_ENV = "REQUEST_CACHE_CLASS_NAME"
REQUEST_CACHE_SHIM = "sglang.srt.mem_cache.request_cache"
SGLANG_PYTHON_PATH_ENV = "OMNI_FLOW_SGLANG_PYTHON_PATH"


@dataclass(frozen=True)
class SglangBootstrapState:
    """Immutable result of selecting one bundled SGLang adapter."""

    project_root: str
    bundled_python_path: str
    request_cache_module: str
    request_cache_class: str
    selector_conflict: Optional[str] = None


def project_root_from_runtime_module() -> str:
    """Return the checkout root containing ``omni_flow`` and ``sglang``."""

    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def prepend_import_path(path: str) -> None:
    """Make ``path`` win in this process and multiprocessing children.

    Ray can reuse an idle worker whose original ``PYTHONPATH`` did not contain
    the project checkout.  SGLang then starts scheduler workers of its own, so
    both the current ``sys.path`` and the inherited ``PYTHONPATH`` must be
    repaired.  The operation is ordered and idempotent.
    """

    normalized = os.path.abspath(path)
    sys.path[:] = [
        normalized,
        *(
            entry
            for entry in sys.path
            if os.path.abspath(entry or os.curdir) != normalized
        ),
    ]
    inherited = os.environ.get("PYTHONPATH", "")
    entries = [entry for entry in inherited.split(os.pathsep) if entry]
    entries = [entry for entry in entries if os.path.abspath(entry) != normalized]
    os.environ["PYTHONPATH"] = os.pathsep.join([normalized, *entries])


def _is_within(path: str, parent: str) -> bool:
    try:
        return os.path.commonpath(
            [os.path.abspath(path), os.path.abspath(parent)]
        ) == os.path.abspath(parent)
    except (TypeError, ValueError):
        return False


def _module_paths(module: ModuleType) -> Tuple[str, ...]:
    paths = []
    source = getattr(module, "__file__", None)
    if source:
        paths.append(os.path.abspath(source))
    package_paths = getattr(module, "__path__", None)
    if package_paths is not None:
        for entry in package_paths:
            if entry:
                paths.append(os.path.abspath(entry))
    return tuple(dict.fromkeys(paths))


def loaded_sglang_origin_conflicts(
    bundled_python_path: str,
) -> Dict[str, Tuple[str, ...]]:
    """Return loaded ``sglang`` modules that do not come from the bundle."""

    conflicts: Dict[str, Tuple[str, ...]] = {}
    for name, module in tuple(sys.modules.items()):
        if name != "sglang" and not name.startswith("sglang."):
            continue
        if module is None:
            continue
        outside = tuple(
            path
            for path in _module_paths(module)
            if not _is_within(path, bundled_python_path)
        )
        if outside:
            conflicts[name] = outside
    return conflicts


def _raise_for_loaded_origin_conflicts(bundled_python_path: str) -> None:
    conflicts = loaded_sglang_origin_conflicts(bundled_python_path)
    if conflicts:
        raise RuntimeError(
            "incompatible mixed SGLang runtime: modules were loaded before "
            f"the bundled path was selected; conflicts={conflicts}, "
            f"expected_root={bundled_python_path!r}. Start a fresh role "
            "process with the bundled SGLang path available."
        )


def _cached_request_cache_identity() -> Tuple[Optional[str], Optional[str]]:
    shim = sys.modules.get(REQUEST_CACHE_SHIM)
    if shim is None:
        return None, None
    request_cache = getattr(shim, "RequestCache", None)
    if request_cache is None:
        return None, None
    return (
        getattr(request_cache, "__module__", None),
        getattr(request_cache, "__name__", None),
    )


def bootstrap_bundled_sglang(
    request_cache_module: str,
    *,
    request_cache_class: str = "RequestCache",
    project_root: Optional[str] = None,
) -> SglangBootstrapState:
    """Select the bundled SGLang and one role-specific RequestCache adapter.

    If SGLang's request-cache shim is already loaded with another adapter, the
    conflict is recorded rather than raised.  Test discovery legitimately
    imports the LLM and diffusion adapters in one interpreter.  Constructing
    an Engine is different: :func:`validate_sglang_runtime_contract` rejects
    the cached mismatch before weights are loaded.
    """

    if not isinstance(request_cache_module, str) or not request_cache_module:
        raise ValueError("request_cache_module must be a non-empty module name")
    if not isinstance(request_cache_class, str) or not request_cache_class:
        raise ValueError("request_cache_class must be a non-empty class name")

    resolved_root = os.path.abspath(project_root or project_root_from_runtime_module())
    configured_path = os.environ.get(SGLANG_PYTHON_PATH_ENV)
    bundled = os.path.abspath(
        configured_path or os.path.join(resolved_root, "sglang", "python")
    )
    if not os.path.isdir(os.path.join(bundled, "sglang")):
        raise RuntimeError(
            "the patched SGLang Python tree is unavailable: "
            f"expected {bundled!r}. Set {SGLANG_PYTHON_PATH_ENV} to the "
            "directory containing the compatible patched 'sglang' package."
        )

    # A path mutation cannot repair classes already imported from elsewhere.
    _raise_for_loaded_origin_conflicts(bundled)
    # Spawned SGLang workers import both the bundled runtime and the selected
    # ``omni_flow.*.request_cache`` adapter.  Ray actors are not guaranteed to
    # keep the driver's checkout as their cwd, so make both imports explicit
    # in the inherited environment.  Apply root first, then bundle, to retain
    # the required ``bundle : project : inherited`` order.
    prepend_import_path(resolved_root)
    prepend_import_path(bundled)

    selector_conflict = None
    shim = sys.modules.get(REQUEST_CACHE_SHIM)
    if shim is None:
        os.environ[REQUEST_CACHE_MODULE_ENV] = request_cache_module
        os.environ[REQUEST_CACHE_CLASS_ENV] = request_cache_class
    else:
        cached_module, cached_class = _cached_request_cache_identity()
        if (cached_module, cached_class) != (
            request_cache_module,
            request_cache_class,
        ):
            selector_conflict = (
                f"{REQUEST_CACHE_SHIM} already cached "
                f"{cached_module or '<none>'}.{cached_class or '<none>'}; "
                f"requested {request_cache_module}.{request_cache_class}"
            )
        else:
            # Keep spawned children aligned with the already-cached parent.
            os.environ[REQUEST_CACHE_MODULE_ENV] = request_cache_module
            os.environ[REQUEST_CACHE_CLASS_ENV] = request_cache_class

    return SglangBootstrapState(
        project_root=resolved_root,
        bundled_python_path=bundled,
        request_cache_module=request_cache_module,
        request_cache_class=request_cache_class,
        selector_conflict=selector_conflict,
    )


def _object_origin(obj: Any) -> str:
    try:
        return inspect.getsourcefile(obj) or inspect.getfile(obj)
    except (OSError, TypeError):
        module = sys.modules.get(getattr(obj, "__module__", ""))
        return getattr(module, "__file__", None) or "<unknown>"


def validate_sglang_import_origins(
    state: SglangBootstrapState,
    *,
    server_args_cls: Any,
    engine_cls: Any,
) -> Dict[str, str]:
    """Fail fast if core runtime classes are not from the bundled tree."""

    origins = {
        "server_args": _object_origin(server_args_cls),
        "engine": _object_origin(engine_cls),
    }
    current_conflicts = loaded_sglang_origin_conflicts(state.bundled_python_path)
    wrong = {
        name: origin
        for name, origin in origins.items()
        if origin == "<unknown>" or not _is_within(origin, state.bundled_python_path)
    }
    if current_conflicts or wrong:
        raise RuntimeError(
            "incompatible SGLang runtime origins: "
            f"current_conflicts={current_conflicts}, "
            f"outside_bundled_tree={wrong}, expected_root="
            f"{state.bundled_python_path!r}"
        )
    return origins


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
    require_diffusion_hooks: bool = False,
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

    required_fields = set()
    if require_request_cache:
        required_fields.update({"enable_request_cache", "request_cache_config"})
    if require_external_kv:
        required_fields.update({"enable_request_cache", "enable_omni_kv_cache"})
    if require_diffusion_hooks or require_external_forward:
        required_fields.update({"enable_request_cache", "enable_omni_kv_cache"})
    declared_fields = set(getattr(server_args_cls, "__dataclass_fields__", {}))
    missing_fields = sorted(required_fields - declared_fields)

    missing_symbols = []
    selection_errors = []
    needs_adapter = bool(
        require_request_cache
        or require_external_kv
        or require_diffusion_hooks
        or require_external_forward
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
        if require_external_kv:
            adapter_methods.update(
                {
                    "alloc_global_params",
                    "free_global_params",
                    "kv_pool_barrier",
                    "negotiate_global_params_page_count",
                }
            )
        if require_diffusion_hooks:
            adapter_methods.add("register_scheduler_endpoints")
            # Patched Scheduler installs the hooks only while at least one
            # RequestCache activation flag is on.  A native-KV diffusion
            # backbone without either flag cannot currently reach its RPC
            # hooks; reject it before Engine spends time loading weights.
            if not (
                require_request_cache
                or require_external_kv
                or bool(getattr(server_args, "enable_request_cache", False))
                or bool(getattr(server_args, "enable_omni_kv_cache", False))
            ):
                selection_errors.append(
                    "diffusion hooks require enable_request_cache or "
                    "enable_omni_kv_cache"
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
                    "sglang.srt.mem_cache.memory_pool"
                )
            except Exception as exc:
                raise RuntimeError(
                    "incompatible SGLang external KV runtime: failed to "
                    "import sglang.srt.mem_cache.memory_pool"
                ) from exc
            origins["memory_pool"] = (
                getattr(memory_pool, "__file__", None) or "<unknown>"
            )
            if not callable(
                getattr(
                    memory_pool,
                    "_get_initialized_omni_kv_request_cache",
                    None,
                )
            ):
                missing_symbols.append(
                    "memory_pool._get_initialized_omni_kv_request_cache"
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
            f"diffusion_hooks={bool(require_diffusion_hooks)}, "
            f"external_forward={bool(require_external_forward)}, "
            f"missing ServerArgs fields={missing_fields}, "
            f"missing symbols={sorted(missing_symbols)}, "
            f"selection errors={selection_errors}, origins={origins}, "
            f"expected bundled tree at {state.bundled_python_path!r}"
        )
    return origins


__all__ = [
    "REQUEST_CACHE_CLASS_ENV",
    "REQUEST_CACHE_MODULE_ENV",
    "SGLANG_PYTHON_PATH_ENV",
    "SglangBootstrapState",
    "bootstrap_bundled_sglang",
    "loaded_sglang_origin_conflicts",
    "prepend_import_path",
    "project_root_from_runtime_module",
    "validate_sglang_import_origins",
    "validate_sglang_runtime_contract",
]
