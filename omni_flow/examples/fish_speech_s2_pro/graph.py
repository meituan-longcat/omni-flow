"""Fish Speech S2-Pro: native Entry prompt planning -> SGLang prefill/decode AR -> audio decoder."""

from omni_flow.control_flow.sdk.graph import GlobalParameters, Placeholder, Role, SessionLoadBalance

kv_cache = GlobalParameters(equivalent="kv_cache")
talker = Role(launch_order=1, needs_kv_pool_barrier=True)
audio_decoder = Role(launch_order=0)
entry = Role(launch_order=2)
tts_request = Placeholder()

(
    full_text_ids,
    request_step,
    parsed_request,
    request_hash,
    max_new_tokens,
    sampling_params,
    input_extra_infos,
) = entry.parse_request(
    inputs_or=[[tts_request]],
    config={
        "join_mode": True,
        "request_parser": {
            "implementation": "fish_speech.parse_request",
            "class": (
                "omni_flow.examples.fish_speech_s2_pro.role_impl."
                "talker_request.FishSpeechS2ProTalkerRequestParser"
            ),
            "source_role": "talker",
        },
    },
    load_balance=SessionLoadBalance(),
)

audio_codes, sequence_no, is_final, frame_count, generation_id, decoder_context = (
    talker.generate(
        global_parameters=[kv_cache],
        load_balance=SessionLoadBalance(),
        inputs_or=[
            [
                full_text_ids,
                request_step,
                max_new_tokens,
                sampling_params,
                input_extra_infos,
            ],
        ],
        passthrough_keys={"sampling_params": {}, "input_extra_infos": {}},
        config={"assemble_input": True},
    )
)

(
    audio_parts,
    sample_rate,
    decoded_sequence_no,
    decoder_finish,
    decoder_metadata,
) = audio_decoder.decode(
    inputs=[
        audio_codes,
        sequence_no,
        is_final,
        frame_count,
        generation_id,
        decoder_context,
    ],
    output_name_map={"sequence_no": "decoded_sequence_no"},
    load_balance=SessionLoadBalance(),
)

entry._graph_call(
    name="speech",
    inputs=[tts_request],
    wait_outputs=[
        audio_parts,
        sample_rate,
        decoded_sequence_no,
        decoder_finish,
        decoder_metadata,
    ],
)
