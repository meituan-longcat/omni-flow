"""One finite OmniFlow graph call for one PersonaPlex 80 ms duplex frame.

The caller repeatedly invokes ``duplex_step`` with the same ``session_id`` and
a new graph-call id.  Session load balancing keeps Moshi KV/history, the Mimi
encoder cache and the Mimi decoder cache affine to their respective replicas.
There is deliberately no graph-internal loop and no business finish flag: the
bounded DAG is closed by OmniFlow's automatic SYSTEM_FINISH record.
"""

from omni_flow.control_flow.graph.graph_define import (
    BatchingStrategy,
    GlobalParameters,
    Placeholder,
    Role,
    SessionLoadBalance,
)


history_info = GlobalParameters()
kv_cache = GlobalParameters(recomputable=True)

mimi_encoder = Role(launch_order=0)
mimi_decoder = Role(launch_order=0)
moshi = Role(launch_order=1)
entry = Role(launch_order=2)

input_request = Placeholder()

(
    audio,
    frame_sequence_no,
    operation,
    requested_prefill,
    prompt_token_ids,
    generation_id,
    stream_id,
    session_final,
    sampling_params,
    input_extra_infos,
) = moshi.parse_request(
    inputs=[input_request],
    load_balance=SessionLoadBalance(),
)

user_codes = mimi_encoder.encode(
    inputs=[audio, stream_id, frame_sequence_no, operation],
    batching_strategy=BatchingStrategy.DynamicBatching,
    load_balance=SessionLoadBalance(),
)

prefill_len, kv_prefix_len, actual_prefill = moshi.join_input(
    inputs=[
        user_codes,
        frame_sequence_no,
        operation,
        requested_prefill,
        prompt_token_ids,
        input_extra_infos,
    ],
    global_parameters=[history_info],
    load_balance=SessionLoadBalance(),
)

(
    output_text,
    output_tokens,
    text_sequence_no,
    audio_codes,
    sequence_no,
    is_final,
    frame_count,
    decoder_generation_id,
    decoder_context,
    model_metadata,
) = moshi.generate(
    inputs=[
        user_codes,
        frame_sequence_no,
        operation,
        requested_prefill,
        prompt_token_ids,
        generation_id,
        session_final,
        sampling_params,
        input_extra_infos,
        prefill_len,
        kv_prefix_len,
        actual_prefill,
    ],
    output_name_map={"generation_id": "decoder_generation_id"},
    global_parameters=[history_info, kv_cache],
    load_balance=SessionLoadBalance(),
)

(
    audio_parts,
    sample_rate,
    decoded_sequence_no,
    decoder_metadata,
) = mimi_decoder.decode(
    inputs=[
        audio_codes,
        sequence_no,
        is_final,
        frame_count,
        decoder_generation_id,
        decoder_context,
    ],
    input_name_map={"decoder_generation_id": "generation_id"},
    output_name_map={"sequence_no": "decoded_sequence_no"},
    load_balance=SessionLoadBalance(),
)

entry._graph_call(
    name="duplex_step",
    inputs=[input_request],
    wait_outputs_or=[
        [output_text, output_tokens, text_sequence_no, model_metadata],
        [audio_parts, sample_rate, decoded_sequence_no, decoder_metadata],
    ],
)
