"""Cosmos3 UND-prefill role on Compute Flow's SGLang backend."""

from __future__ import annotations


import os

os.environ.setdefault(
    "SGLANG_EXTERNAL_MODEL_PACKAGE",
    "omni_flow.examples.cosmos3.role_impl.modeling",
)

from omni_flow.compute_flow.llm.llm_backend import SglangBackend


class Cosmos3LlmBackend(SglangBackend):
    """Tokenize official prompt layout and publish immutable UND K/V."""

    flatten_inputs = True

    def __init__(self, name, graph_path, config, **kwargs):
        import copy
        config = copy.deepcopy(config)
        config["completion_input_exports"] = {
            "prefix_hash_ids": {"sources": ["joined_hash_ids", "joined_input_ids", "input_ids"], "retain_input": True},
            "negative_input_ids": {"sources": ["negative_input_ids"]},
            "diffusion_params": {"sources": ["diffusion_params"]},
            "decode_context": {"sources": ["decode_context"]},
        }
        super().__init__(name=name, graph_path=graph_path, config=config, **kwargs)

    def _validate_server_args(self) -> None:
        if int(getattr(self.server_args, "pp_size", 1) or 1) != 1:
            raise ValueError("Cosmos3 currently requires pp_size=1")
        if not bool(getattr(self.server_args, "disable_radix_cache", False)):
            raise ValueError(
                "Cosmos3 generator requires disable_radix_cache=true: Edge "
                "text K slots are normalized for the GEN consumer and cannot "
                "serve as a later UND radix prefix"
            )


__all__ = ["Cosmos3LlmBackend"]
