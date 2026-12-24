"""MiniMax H3 joint video/audio generation graph.

The graph owns deployment and component placement. The diffusion Role validates
the immutable model Program and owns only request-local denoise state; no
model-specific ``PipelineStage`` is exposed to Compute Flow. Semantic chunks
flow through the same decode/mux nodes as independent, ordered graph frames.
"""

from omni_flow.control_flow.sdk.graph import KeyedLoadBalance, Placeholder, Role, SessionLoadBalance


request_parser = Role(launch_order=0)
context = Role(launch_order=0)
diffusion = Role(launch_order=1)
muxer = Role(launch_order=2)
entry = Role(launch_order=3)

input_request = Placeholder()
(
    task_route,
    prompt,
    reference_plan,
    generation_params,
    output_contract,
    hash_id,
) = request_parser.parse_request(inputs_or=[[input_request]], config={"join_mode": True})

# Qwen and both VAEs fit together on one H20 and share one component owner.
# This avoids three actor-local copies and loads each visual reference once.
(
    text_embeddings,
    text_tags,
    video_condition_rows,
    audio_condition_rows,
    condition_metadata,
) = context.encode(
    inputs_or=[
        [
            hash_id,
            prompt,
            reference_plan,
            generation_params,
            task_route,
        ]
    ],
    load_balance=KeyedLoadBalance(input_key_name="hash_id"),
)

(
    video_latent,
    audio_latent,
    generation_metadata,
    streamed_output_contract,
) = diffusion.generate(
    inputs_or=[
        [
            task_route,
            text_embeddings,
            text_tags,
            video_condition_rows,
            audio_condition_rows,
            condition_metadata,
            generation_params,
            output_contract,
        ]
    ],
    # Diffusion V2 performs its own max-total-token/row/page/byte admission.
    # Graph-level DynamicBatching must not fuse whole denoise programs.
    load_balance=SessionLoadBalance(),
)

(
    decoded_video,
    decoded_audio,
    decoded_metadata,
    decoded_output_contract,
) = context.decode(
    inputs_or=[
        [
            video_latent,
            audio_latent,
            generation_metadata,
            streamed_output_contract,
        ]
    ],
    load_balance=SessionLoadBalance(),
)
response = muxer.mux(
    inputs_or=[
        [
            decoded_video,
            decoded_audio,
            decoded_metadata,
            decoded_output_contract,
        ]
    ],
    load_balance=SessionLoadBalance(),
)

entry._graph_call(
    name="generate_video",
    inputs=[input_request],
    wait_outputs=[response],
)
