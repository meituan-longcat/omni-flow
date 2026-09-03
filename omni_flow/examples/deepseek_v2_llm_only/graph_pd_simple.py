"""KV-only DeepSeek-V2 prefill/decode graph.

The prefill role consumes the complete prompt and samples the handoff token.
The decode role passes the complete prompt and handoff token directly to
``generate``; SglangBackend concatenates them before engine execution.
"""

from omni_flow.control_flow.graph.graph_define import (
    GlobalParameters,
    Placeholder,
    Role,
    SessionLoadBalance,
)


kv_cache = GlobalParameters(equivalent="kv_cache", recomputable=True)

llm = Role(launch_order=0, needs_kv_pool_barrier=True)
llm_prefill = Role(launch_order=0, needs_kv_pool_barrier=True)
entry = Role(launch_order=1)

input_request = Placeholder()

(
    full_text_ids,
    max_new_tokens,
    sampling_params,
    input_extra_infos,
) = llm_prefill.parse_request(
    inputs_or=[[input_request]],
    config={"join_mode": True},
)

(
    prefill_output_text,
    prefill_output_tokens,
    prefill_step,
    decode_prefill_len,
    decode_kv_prefix_len,
    prefill_remaining_tokens,
) = llm_prefill.generate(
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
    inputs_or=[
        [
            full_text_ids,
            prefill_output_tokens,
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
        [prefill_output_text, prefill_output_tokens, prefill_step],
    ],
    wait_output_name_map={
        "prefill_output_text": "output_text",
        "prefill_output_tokens": "output_tokens",
        "prefill_step": "step",
    },
)
