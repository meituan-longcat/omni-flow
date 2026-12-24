# SPDX-License-Identifier: Apache-2.0
"""Shared early bootstrap and import-origin checks for bundled SGLang.

This module deliberately imports only the Python standard library.  Callers
must be able to import it before *any* :mod:`sglang` module: changing
``sys.path`` after SGLang has been loaded can create a process containing a
mixture of the bundled and system installations.

Engine capability validation lives in ``llm.backends.sglang.runtime_contract``.  Importing an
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
from typing import Any, Dict, Optional, Tuple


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

    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", ".."))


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


def select_bundled_sglang_path(*, project_root: Optional[str] = None) -> Tuple[str, str]:
    """Select patched tokenizer/template utilities without choosing a KV adapter.

    Entry needs SGLang's tokenizer fixes and chat-template processing, but owns
    no engine or RequestCache. Preserve adapter selection for compute workers.
    """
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

    return resolved_root, bundled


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

    resolved_root, bundled = select_bundled_sglang_path(project_root=project_root)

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
]
