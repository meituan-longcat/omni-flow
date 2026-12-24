"""Exercise FP8 KV native storage using the shared GQA GPU lifecycle fixture."""
from .native_gqa_fixture import configure_model, request_tensors, validate


def engine_kwargs(tp_size):
    return {'kv_cache_dtype': 'fp8_e4m3'}
