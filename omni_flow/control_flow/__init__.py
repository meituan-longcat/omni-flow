"""Rust control-flow service and its Python business SDK boundaries.

The native extension is required for graph compilation, execution and service
orchestration; this package does not select another control-flow implementation.
"""
from pkgutil import extend_path

# The main project may be editable while native wheels are installed
# in site-packages. Both locations contribute to this same Rust package.
__path__ = extend_path(__path__, __name__)

from functools import cache
from importlib import import_module


class NativeBindingsUnavailable(ImportError):
    pass


@cache
def native():
    try:
        return import_module('omni_flow.control_flow._native')
    except ModuleNotFoundError as exc:
        if exc.name != 'omni_flow.control_flow._native':
            raise
        raise NativeBindingsUnavailable(
            'Rust control-flow Python bindings are unavailable. Build this package '
            'with maturin and the python feature before starting a control-flow service.'
        ) from exc
