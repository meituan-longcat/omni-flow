"""Select the LLM startup adapter without loading the serving runtime.

The backend freezes the environment selection once. The startup adapter owns
its configuration, resource binding and engine construction; native Data Flow
retains resource ownership.
"""
import os
from collections.abc import Mapping

LLM_ENGINE_ENV = "OMNI_FLOW_LLM_ENGINE"
SUPPORTED_LLM_ENGINES = ("sglang",)


def available_llm_engines() -> tuple[str, ...]:
    return SUPPORTED_LLM_ENGINES


class EngineIntegrationUnavailable(RuntimeError):
    """The engine cannot satisfy the requested integration contract."""


def select_llm_engine(environ: Mapping[str, str] | None = None) -> str:
    source = os.environ if environ is None else environ
    name = source.get(LLM_ENGINE_ENV, "sglang").strip().lower()
    supported = available_llm_engines()
    if name not in supported:
        raise ValueError(
            f"{LLM_ENGINE_ENV} must be one of {supported}; got {name!r}"
        )
    return name


def create_engine_startup(name: str):
    """Route the frozen selection; never reread the process environment."""
    if name == "sglang":
        from omni_flow.compute_flow.llm.backends.sglang.initialization import SglangStartup
        return SglangStartup()
    raise ValueError(f"Unsupported LLM engine: {name!r}")
