"""BAGEL delegates generation, cancellation and close to the native owner."""
from omni_flow.compute_flow.llm.llm_backend import SglangBackend
from omni_flow.examples.bagel_pipeline.role_impl.bagel_llm import BagelLlmBackend


def test_bagel_uses_native_generate_owner():
    assert issubclass(BagelLlmBackend, SglangBackend)
    assert '__init__' not in vars(BagelLlmBackend)
    assert '_generate_with_inputs' not in vars(BagelLlmBackend)
    assert 'cancel_generate' not in vars(BagelLlmBackend)
