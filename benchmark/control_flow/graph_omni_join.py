"""Model-free Qwen3-Omni-shaped graph covering all three control-flow modes:

1. Sequential (`Direct` + `SessionLoadBalance`): `entry.parse_request`,
   `vision_encoder.encode`, and `audio_decoder.decode`.
2. Activate-by-Count (`Abc` + `inputs_or` + `KeyedLoadBalance` + `DynamicBatching`
   + `passthrough_keys`): `worker.generate` joining N vision frames + 1 text frame.
3. Diamond (`PrefixJoin` + causal `LeaseMembership`/`LeaseSeal`): `worker.generate`
   fans out `value` directly to `entry` and `audio_codes` through `audio_decoder.decode`,
   which converge on `entry._graph_call(..., wait_outputs=[value, decoded_audio])`.
"""
from omni_flow.control_flow.sdk.graph import (
    BatchingStrategy,
    KeyedLoadBalance,
    Placeholder,
    Role,
    SessionLoadBalance,
)

vision_encoder = Role(launch_order=0)
audio_decoder = Role(launch_order=0)
worker = Role(launch_order=1)
entry = Role(launch_order=2)

request = Placeholder()
start = Placeholder()

(
    request_step,
    pad_token_id,
    hash_id,
    image,
    modality_offset,
    modality_source_length,
    full_text_ids,
    image_count,
    max_new_tokens,
    sampling_params,
    input_extra_infos,
) = entry.parse_request(
    inputs_or=[[request, start]],
    load_balance=SessionLoadBalance(),
)

(
    visual_emb,
    input_deepstack_embeds,
    image_grid_thw,
) = vision_encoder.encode(
    load_balance=KeyedLoadBalance(input_key_name="hash_id"),
    inputs_or=[[image, hash_id]],
    batching_strategy=BatchingStrategy.DynamicBatching,
)

value, audio_codes = worker.generate(
    load_balance=SessionLoadBalance(),
    inputs_or=[
        [
            visual_emb,
            input_deepstack_embeds,
            image_grid_thw,
            modality_offset,
            modality_source_length,
            pad_token_id,
            hash_id,
        ],
        [
            full_text_ids,
            image_count,
            request_step,
            max_new_tokens,
            sampling_params,
            input_extra_infos,
        ],
    ],
    activate_by_count={
        "image_grid_thw": image_count,
        "full_text_ids": 1,
    },
    passthrough_keys={"sampling_params": {}, "input_extra_infos": {}},
)

decoded_audio = audio_decoder.decode(
    inputs=[audio_codes],
    load_balance=SessionLoadBalance(),
)

entry._graph_call(
    name="run",
    inputs=[request, start],
    wait_outputs=[value, decoded_audio],
)
