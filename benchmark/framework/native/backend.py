"""Startup declaration of a numerical mock over the production LLM backend."""
from omni_flow.compute_flow.llm.llm_backend import LlmBackend
from .startup import NativeMockStartup


class Backend(LlmBackend):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, engine_startup=NativeMockStartup(), **kwargs)
