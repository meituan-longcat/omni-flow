"""Independent recurrent draft with its own sliding-window state."""
from .native_auxiliary_linear_fixture import (
    configure_native, configure_sglang_native, sglang_engine_kwargs,
)
from . import native_auxiliary_linear_fixture as base


def build_checkpoint(directory, tp_size):
    return base.build_checkpoint(directory, tp_size, draft_window=True)


def validate_sglang_startup(adapter):
    base.validate_sglang_startup(adapter)
    for row in adapter._serving_descriptors():
        fields = row['state_checkpoint_fields']
        assert any(name.startswith('auxiliary.') and 'window' in name for name in fields), fields
