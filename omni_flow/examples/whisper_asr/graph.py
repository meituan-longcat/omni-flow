"""Split Whisper graph: batched audio encoder plus SGLang decoder."""

from omni_flow.control_flow.graph.graph_define import (
    BatchingStrategy,
    GlobalParameters,
    Placeholder,
    Role,
    SessionLoadBalance,
)

kv_cache = GlobalParameters(equivalent="kv_cache", recomputable=True)
decoder = Role(launch_order=0)
audio_encoder = Role(launch_order=1)
entry = Role(launch_order=2)
input_request = Placeholder()

audio, input_ids, sampling_params = decoder.parse_request(inputs=[input_request])
encoder_hidden_states = audio_encoder.encode(
    inputs=[audio], batching_strategy=BatchingStrategy.DynamicBatching,
)
output_text, output_tokens, step, finish = decoder.generate(
    inputs=[input_ids, encoder_hidden_states, sampling_params],
    global_parameters=[kv_cache],
    load_balance=SessionLoadBalance(),
)

# ``finish`` is present on every streamed decoder callback (including when its
# value is False).  Graph finish sinks are presence based, so wiring that value
# to ``finish_flags_or`` would terminate once per token.  Leave it unconsumed
# and expose only the framework's single SYSTEM_FINISH terminal.
entry._graph_call(
    name="send_request",
    inputs=[input_request],
    wait_outputs=[output_text, output_tokens, step],
)
