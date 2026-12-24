"""KV-backed text generation through the common v2 sequence boundary."""

from omni_flow.control_flow.sdk.graph import Role, Placeholder, GlobalParameters, SessionLoadBalance

kv_cache = GlobalParameters()
llm = Role(launch_order=0)
entry = Role(launch_order=1)
input_request = Placeholder()

full_text_ids, request_step, max_new_tokens, sampling_params, input_extra_infos = (
    entry.parse_request(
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
)
output_text, output_tokens, step = llm.generate(
    global_parameters=[kv_cache],
    load_balance=SessionLoadBalance(),
    inputs_or=[
        [
            full_text_ids,
            request_step,
            max_new_tokens,
            sampling_params,
            input_extra_infos,
        ]
    ],
    config={"assemble_input": True, "strip_bos_on_append": True},
)
entry._graph_call(
    name="send_request",
    inputs=[input_request],
    wait_outputs=[output_text, output_tokens, step],
)
