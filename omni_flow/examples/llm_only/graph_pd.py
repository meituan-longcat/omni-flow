"""Unified prefill/decode LLM-only graph for Dense, Linear, and SWA models.

The prefill role computes the prompt, publishes KV pages and any sparse state
checkpoints (e.g., SWA window pages or linear/Mamba state), and samples the
handoff token. The decode role restores the matched KV prefix and required
sparse state and continues generation.
"""

from omni_flow.control_flow.sdk.graph import GlobalParameters, Placeholder, Role, SessionLoadBalance


kv_cache = GlobalParameters(equivalent="kv_cache")

llm = Role(launch_order=0, needs_kv_pool_barrier=True)
llm_prefill = Role(launch_order=0, needs_kv_pool_barrier=True)
entry = Role(launch_order=1)

input_request = Placeholder()

(
    full_text_ids,
    max_new_tokens,
    sampling_params,
    input_extra_infos,
) = entry.parse_request(
    inputs_or=[[input_request]],
    config={
        "join_mode": True,
        "request_parser": {
            "implementation": "entry.parse_text_request",
            "class": "omni_flow.compute_flow.entry.preprocess.runtime.RequestParser",
            "source_role": "llm_prefill",
        },
    },
)

(
    prefill_output_text,
    prefill_output_tokens,
    prefill_step,
    decode_prefill_len,
    decode_kv_prefix_len,
    prefill_remaining_tokens,
) = llm_prefill.generate(
    config={"as_llm_prefill": True},
    inputs_or=[
        [
            full_text_ids,
            max_new_tokens,
            sampling_params,
            input_extra_infos,
        ],
    ],
    input_name_map={"full_text_ids": "input_ids"},
    global_parameters=[kv_cache],
    load_balance=SessionLoadBalance(),
    output_name_map={
        "output_text": "prefill_output_text",
        "output_tokens": "prefill_output_tokens",
        "step": "prefill_step",
        "prefill_len": "decode_prefill_len",
        "kv_prefix_len": "decode_kv_prefix_len",
        "max_new_tokens": "prefill_remaining_tokens",
    },
)

output_text, output_tokens, step = llm.generate(
    config={"assembled_input_concat_map": {"input_ids": ["input_ids", "append_input_ids"]}},
    inputs_or=[
        [
            full_text_ids,
            prefill_output_tokens,
            prefill_output_text,
            prefill_step,
            decode_prefill_len,
            decode_kv_prefix_len,
            prefill_remaining_tokens,
            sampling_params,
            input_extra_infos,
        ],
    ],
    input_name_map={
        "full_text_ids": "input_ids",
        "prefill_output_tokens": "append_input_ids",
        "decode_prefill_len": "prefill_len",
        "decode_kv_prefix_len": "kv_prefix_len",
        "prefill_remaining_tokens": "max_new_tokens",
    },
    global_parameters=[kv_cache],
    load_balance=SessionLoadBalance(),
)

entry._graph_call(
    name="send_request",
    inputs=[input_request],
    wait_outputs_or=[
        [output_text, output_tokens, step],
    ],
)
