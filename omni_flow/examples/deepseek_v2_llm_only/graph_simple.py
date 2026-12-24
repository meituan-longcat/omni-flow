"""Minimal DeepSeek-V2 text graph.

The request carries the complete OpenAI ``messages`` history.  ``parse_request``
emits that complete token list once and ``generate`` consumes it directly.
Only the external KV cache is bound: there is no history tensor store,
``join_input`` node, or graph-side embedding lookup.
"""

from omni_flow.control_flow.sdk.graph import GlobalParameters, Placeholder, Role, SessionLoadBalance


kv_cache = GlobalParameters()

llm = Role(launch_order=0)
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
            "source_role": "llm",
        },
    },
)

output_text, output_tokens, step = llm.generate(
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
)

entry._graph_call(
    name="send_request",
    inputs=[input_request],
    wait_outputs=[output_text, output_tokens, step],
)
