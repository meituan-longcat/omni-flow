"""Native PD: stream source capabilities before the prefill receiver ACK.

Use with an engine configured for native PD transport. The receiver consumes
its full prompt and the bootstrap token from the authenticated transfer event;
there is no append-token or published-history dependency on P's terminal frame.
"""
from omni_flow.control_flow.sdk.graph import GlobalParameters, Placeholder, Role, SessionLoadBalance

kv_cache = GlobalParameters(equivalent="kv_cache")
llm = Role(launch_order=0, needs_kv_pool_barrier=True)
llm_prefill = Role(launch_order=0, needs_kv_pool_barrier=True)
entry = Role(launch_order=1)
input_request = Placeholder()

full_text_ids, max_new_tokens, sampling_params, input_extra_infos = entry.parse_request(
    inputs_or=[[input_request]],
    config={"join_mode": True, "request_parser": {
        "implementation": "entry.parse_text_request",
        "class": "omni_flow.compute_flow.entry.preprocess.runtime.RequestParser",
        "source_role": "llm_prefill"}},
)

native_pd_bootstrap = llm_prefill.generate(
    config={"as_llm_prefill": True},
    inputs_or=[[full_text_ids, max_new_tokens, sampling_params, input_extra_infos]],
    input_name_map={"full_text_ids": "input_ids"},
    global_parameters=[kv_cache], load_balance=SessionLoadBalance(),
)

output_text, output_tokens, step = llm.generate(
    inputs_or=[[full_text_ids, max_new_tokens, sampling_params, input_extra_infos],
               [native_pd_bootstrap]],
    # The default prefix join waits for P's source lease to close. Both
    # control inputs are single frames, so use the existing count trigger
    # while P remains active until the actual receiver ACK.
    activate_by_count={"full_text_ids": 1, "native_pd_bootstrap": 1},
    input_name_map={"full_text_ids": "input_ids"},
    global_parameters=[kv_cache], load_balance=SessionLoadBalance(),
)

entry._graph_call(name="send_request", inputs=[input_request],
                  wait_outputs=[output_text, output_tokens, step])
