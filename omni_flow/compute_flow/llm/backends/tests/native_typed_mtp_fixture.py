"""Actual MTP kernels plus explicit token-local typed input/output semantics."""
from .native_linear_mtp_accept_fixture import (
    configure_native, configure_sglang_native, engine_kwargs,
    validate_sglang_startup,
)
from . import native_linear_mtp_accept_fixture as base


def build_checkpoint(directory, tp_size):
    import os
    os.environ['SGLANG_EXTERNAL_MODEL_PACKAGE'] = (
        'omni_flow.compute_flow.llm.backends.tests.typed_feedback_models')
    return base.build_checkpoint(directory, tp_size)


def sglang_engine_kwargs(tp_size):
    result = base.sglang_engine_kwargs(tp_size)
    result['disable_overlap_schedule'] = True
    return result
