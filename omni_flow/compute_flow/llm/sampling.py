"""Compute-side sample projection over Rust-owned request families."""


def _control_value(params, key, default):
    """Read a scalar control before MM materializes graph singleton lists."""
    value = params.get(key, default)
    if isinstance(value, (list, tuple)):
        if len(value) != 1:
            raise ValueError(f'{key} requires exactly one request control value')
        value = value[0]
    return value


# Public SDK compatibility name; no Python policy implementation.
from omni_flow_data_flow_v2_native import publication_generation
