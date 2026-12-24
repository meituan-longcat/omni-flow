"""LingBot data graph: parse -> encode -> causal-fast -> decode -> mux -> entry.

Diffusion streams committed latents; Decoder keeps only temporal overlap.
The separate acknowledge interface returns bounded cross-role credits, without
serializing behind the generation interface whose lifetime owns the KV cache.
"""
from omni_flow.control_flow.sdk.graph import KeyedLoadBalance, Placeholder, Role, SessionLoadBalance

request_parser = Role(launch_order=0)
encoder = Role(launch_order=0)
diffusion = Role(launch_order=0)
decoder = Role(launch_order=0)
muxer = Role(launch_order=0)
entry = Role(launch_order=1)

input_request = Placeholder()
normalized_request, hash_id = request_parser.parse_request(inputs=[input_request], config={"join_mode": True})
(prompt_context, condition, intrinsics, relative_poses, stream_geometry, stream_request) = encoder.encode(
    inputs=[normalized_request, hash_id], load_balance=KeyedLoadBalance(input_key_name="hash_id"),
)
latent_chunk, latent_metadata, video_started = diffusion.generate(
    inputs=[prompt_context, condition, intrinsics, relative_poses, stream_geometry, stream_request],
    load_balance=SessionLoadBalance(),
)
video_frames, frame_metadata = decoder.decode(
    inputs=[latent_chunk, latent_metadata], load_balance=SessionLoadBalance(),
)
video_event, decoder_ack = muxer.mux(
    inputs=[video_frames, frame_metadata], load_balance=SessionLoadBalance(),
)
flow_ack = diffusion.acknowledge(
    inputs=[decoder_ack], load_balance=SessionLoadBalance(keep_sequential_order=False),
)
entry._graph_call(
    name="generate_lingbot_world_stream", inputs=[input_request],
    wait_outputs_or=[[video_started], [video_event], [flow_ack]],
)
