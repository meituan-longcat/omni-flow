"""Validate the Rust Data Flow client's native entry point."""
import importlib


def load_client_extension():
    name = "omni_flow_data_flow_v2_native"
    try:
        module = importlib.import_module(name)
        if not callable(getattr(module, "Client", None)):
            raise ImportError(f"{name} has no Client")
        return module.__file__
    except Exception as error:
        raise RuntimeError(
            f"Rust Data Flow client extension cannot load in deployment/worker Python; "
            f"install {name} for this interpreter or set OMNI_FLOW_V2_NATIVE_PYTHONPATH: {error}"
        ) from error
