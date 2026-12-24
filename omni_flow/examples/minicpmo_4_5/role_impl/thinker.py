"""Request protocol and Thinker-to-Talker bridge for MiniCPM-o 4.5."""

from __future__ import annotations


import os
from typing import Any, Dict

import torch

from omni_flow.compute_flow.llm.llm_backend import (
    SglangBackend,
    register_request_cache_param,
)
from omni_flow.compute_flow.llm.request_schema import parse_positive_int_param
from omni_flow.examples.minicpmo_4_5.role_impl.modeling.thinker import (
    THINKER_HIDDEN_STATES_KEY,
)
from omni_flow.examples.minicpmo_4_5.role_impl.official import (
    ensure_official_remote_code_compat,
)


ensure_official_remote_code_compat()
os.environ.setdefault(
    "SGLANG_EXTERNAL_MODEL_PACKAGE",
    "omni_flow.examples.minicpmo_4_5.role_impl.modeling",
)


def _aligned_tts_condition(
    token_ids: torch.Tensor,
    hidden_states: torch.Tensor,
    terminators: set[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pair each generated token with the hidden state after feeding it.

    At decode step ``t`` the model hidden state predicts the newly sampled
    token, so the state returned beside token ``t`` still belongs to the
    preceding input.  The stop-token forward supplies the state for the last
    audible text token.  MiniCPM's native chunk generator performs this same
    one-position carry across chunk boundaries.
    """

    token_ids = torch.as_tensor(token_ids, dtype=torch.long).reshape(-1)
    if hidden_states.ndim != 2:
        hidden_states = hidden_states.reshape(hidden_states.shape[0], -1)
    stop_index = next(
        (
            index
            for index, value in enumerate(token_ids.tolist())
            if int(value) in terminators
        ),
        None,
    )
    # Without a sampled terminator (for example max-token termination), the
    # final sampled token has not been fed back through the Thinker and has no
    # correctly aligned hidden state. Exclude that one token explicitly.
    text_count = (
        int(stop_index)
        if stop_index is not None
        else max(0, min(token_ids.shape[0], hidden_states.shape[0]) - 1)
    )
    if hidden_states.shape[0] < text_count + 1:
        raise RuntimeError(
            "Thinker did not return the stop-step hidden state required for "
            f"MiniCPM TTS alignment: text_tokens={text_count} "
            f"hidden_states={hidden_states.shape[0]}"
        )
    return (
        token_ids[:text_count].contiguous(),
        hidden_states[1 : text_count + 1].contiguous(),
    )


class MiniCPMO45ThinkerRole(SglangBackend):
    """External-tower Thinker with explicit history/KV and speech handoff."""

    def __init__(self, name: str, graph_path: str, config: Dict, **kwargs) -> None:
        config = dict(config)
        config["output_content_references"] = [dict(
            source=THINKER_HIDDEN_STATES_KEY, target="hidden_content",
            output="last-hidden/decode-input-v1")]
        backend_params = config["backend_params"]
        self._talker_bridge_streaming_enabled = bool(
            backend_params.pop("talker_bridge_streaming_enabled", True)
        )
        self._talker_bridge_chunk_tokens = parse_positive_int_param(
            backend_params, "talker_bridge_chunk_tokens", 10
        )
        super().__init__(name=name, graph_path=graph_path, config=config, **kwargs)

    def _configure_request_cache_config(
        self,
        request_cache_config: Dict[str, Any],
        *,
        model_hidden_size: int,
        model_dtype: str,
    ) -> None:
        register_request_cache_param(
            request_cache_config,
            THINKER_HIDDEN_STATES_KEY,
            model_dtype,
            model_hidden_size,
            is_output=True,
            is_server_output=True,
        )


    def _native_business_hook(self):
        """Startup binding; all per-request speech handoff executes in Rust."""
        from omni_minicpmo_bridge_native import thinker_service
        return thinker_service(self._talker_bridge_chunk_tokens,
                               self._talker_bridge_streaming_enabled,
                               self.memory_manager._resources.export_output_service())


__all__ = ["MiniCPMO45ThinkerRole", "_aligned_tts_condition"]
