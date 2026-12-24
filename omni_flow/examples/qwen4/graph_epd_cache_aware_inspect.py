"""Two-stage EPD graph (`vision_encoder.inspect_meta` -> `entry.cache_route` -> `encode`)
for video, remote HTTP(S) media, or encoder-side custom sampling with Cache-Aware short/long Prefill split.
"""

from omni_flow.control_flow.sdk.graph import (
    BatchingStrategy,
    GlobalParameters,
    KeyedLoadBalance,
    Placeholder,
    Role,
    SessionLoadBalance,
)

kv_cache = GlobalParameters(
    equivalent="kv_cache",
    topology={
        "llm_prefill": {"upstream": [], "downstream": ["llm"]},
        "llm_prefill_long": {"upstream": ["llm_prefill"], "downstream": ["llm"]},
        "llm": {"upstream": ["llm_prefill", "llm_prefill_long"], "downstream": []},
    },
)

vision_encoder = Role(launch_order=0)
llm_prefill = Role(launch_order=1, needs_kv_pool_barrier=True)
llm_prefill_long = Role(launch_order=1, needs_kv_pool_barrier=True)
llm = Role(launch_order=1, needs_kv_pool_barrier=True)
entry = Role(launch_order=2)

input_request = Placeholder()

# 1. Parse OpenAI text + multimodal request (generic native parser)
(
    request_step, pad_token_id, hash_id, image, image_url,
    modality_offset, modality_source_length, full_text_ids,
    modality_count, image_count, max_new_tokens, sampling_params, input_extra_infos,
) = entry.parse_request(
    inputs_or=[[input_request]],
    config={
        "join_mode": True,
        "request_parser": {
            "implementation": "entry.parse_multimodal_request",
            "class": "omni_flow.compute_flow.entry.preprocess.runtime.RequestParser",
            "source_role": "llm_prefill",
        },
    },
)

# 2. Stage-1 Vision Encoder metadata inspection (populates L1/L2 cache and returns canonical hash_id + token_len)
(
    modality_hash_id, modality_token_len, image_url,
    modality_offset, modality_source_length, pad_token_id,
) = vision_encoder.inspect_meta(
    load_balance=KeyedLoadBalance(input_key_name="image_url"),
    inputs_or=[[image, image_url, hash_id, modality_offset, modality_source_length, pad_token_id]],
    passthrough_keys={
        "image_url": {}, "modality_offset": {}, "modality_source_length": {}, "pad_token_id": {},
    },
)

# 3. Cache-Aware routing (expands modality spans -> Data Flow prefix query -> short/long Prefill split)
(
    to_short_prefill, to_long_prefill,
    cache_affinity_hints, full_text_ids, modality_count, image_count, request_step,
    max_new_tokens, sampling_params, input_extra_infos,
    image_url, modality_hash_id, modality_token_len, modality_offset, modality_source_length, pad_token_id,
) = entry.cache_route(
    inputs_or=[
        [modality_hash_id, modality_token_len, image_url, modality_offset, modality_source_length, pad_token_id],
        [full_text_ids, modality_count, image_count, request_step, max_new_tokens, sampling_params, input_extra_infos],
    ],
    activate_by_count={"modality_hash_id": image_count, "full_text_ids": 1},
    config={
        "join_mode": True,
        "modality_meta_mode": "encoder_inspect",
        "short_prefill_role": "llm_prefill",
        "long_prefill_role": "llm_prefill_long",
        "decode_role": "llm",
        "global_parameter": "kv_cache",
        "page_tokens": 64,
        "top_k": 3,
    },
)

# 4. Stage-2 Vision Encoder: reuses L1/L2 cache by image_url and streams embeddings directly to chosen Prefill
(
    image_emb, image_grid_thw, hash_id, modality_token_len,
    modality_offset, modality_source_length, pad_token_id,
) = vision_encoder.encode(
    load_balance=KeyedLoadBalance(input_key_name="image_url"),
    inputs_or=[[image_url, modality_hash_id, modality_token_len, modality_offset, modality_source_length, pad_token_id]],
    input_name_map={"modality_hash_id": "hash_id"},
    passthrough_keys={
        "hash_id": {}, "modality_token_len": {}, "modality_offset": {}, "modality_source_length": {}, "pad_token_id": {},
    },
    batching_strategy=BatchingStrategy.DynamicBatching,
)

# 5. Short / Long Prefill roles: receive routing+text from entry.cache_route and await image_emb directly from vision_encoder.encode
_PREFILL_ENC = [image_emb, image_grid_thw, modality_offset, modality_source_length, pad_token_id, hash_id]
_PREFILL_ROUTE = [
    cache_affinity_hints, full_text_ids, modality_count, image_count,
    request_step, max_new_tokens, sampling_params, input_extra_infos,
]
_PREFILL_CFG = {
    "as_llm_prefill": True,
    "assemble_input": True,
    "output_after_completion": True,
    "terminal_output_fields": {
        "joined_input_ids": "input_ids",
        "joined_hash_ids": "hash_ids",
    },
}
_PREFILL_PASS = {"sampling_params": {}, "input_extra_infos": {}, "cache_affinity_hints": {}}
_PREFILL_OUT_MAP = {
    "output_text": "prefill_output_text",
    "output_tokens": "append_input_ids",
    "step": "prefill_step",
}

(
    prefill_output_text, append_input_ids, prefill_step, prefill_len, kv_prefix_len,
    max_new_tokens, cache_affinity_hints, input_ids, hash_ids, sampling_params, input_extra_infos,
) = llm_prefill.generate(
    config=_PREFILL_CFG,
    global_parameters=[kv_cache],
    load_balance=SessionLoadBalance(session_ttl_seconds=0),
    inputs_or=[_PREFILL_ENC, [to_short_prefill, *_PREFILL_ROUTE]],
    activate_by_count={"image_emb": image_count, "to_short_prefill": 1},
    passthrough_keys=_PREFILL_PASS,
    output_name_map=_PREFILL_OUT_MAP,
)
_SHORT_HANDOFF = [
    input_ids, hash_ids, cache_affinity_hints, append_input_ids, prefill_output_text,
    prefill_step, prefill_len, kv_prefix_len, max_new_tokens, sampling_params, input_extra_infos,
]

(
    prefill_output_text, append_input_ids, prefill_step, prefill_len, kv_prefix_len,
    max_new_tokens, cache_affinity_hints, input_ids, hash_ids, sampling_params, input_extra_infos,
) = llm_prefill_long.generate(
    config=_PREFILL_CFG,
    global_parameters=[kv_cache],
    load_balance=SessionLoadBalance(session_ttl_seconds=0),
    inputs_or=[_PREFILL_ENC, [to_long_prefill, *_PREFILL_ROUTE]],
    activate_by_count={"image_emb": image_count, "to_long_prefill": 1},
    passthrough_keys=_PREFILL_PASS,
    output_name_map=_PREFILL_OUT_MAP,
)
_LONG_HANDOFF = [
    input_ids, hash_ids, cache_affinity_hints, append_input_ids, prefill_output_text,
    prefill_step, prefill_len, kv_prefix_len, max_new_tokens, sampling_params, input_extra_infos,
]

# 6. Decode role: receives whichever Prefill branch executed
output_text, output_tokens, step = llm.generate(
    config={"assembled_input_concat_map": {"input_ids": ["input_ids", "append_input_ids"]}},
    global_parameters=[kv_cache],
    load_balance=SessionLoadBalance(session_ttl_seconds=0),
    inputs_or=[_SHORT_HANDOFF, _LONG_HANDOFF],
)

entry._graph_call(
    name="send_request",
    inputs=[input_request],
    wait_outputs_or=[[output_text, output_tokens, step]],
)
