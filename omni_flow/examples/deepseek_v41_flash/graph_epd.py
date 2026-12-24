"""DeepSeek-V4.1-Flash full EPD (Encoder / Prefill / Decode) disaggregated graph.

Routing policies:
- Vision Encoder (E): `KeyedLoadBalance(input_key_name="image_url")` for URL-based
  replica affinity and encoder cache reuse.
- Prefill (P) & Decode (D): `SessionLoadBalance()` paired with Control Flow's
  `scheduling.prefix_affinity` (`mode: on` in resource YAML) so requests route
  by system-prompt prefix hash + session affinity.
- Backend selection: `OMNI_FLOW_LLM_ENGINE=sglang` selects the
  serving engine without changing graph topology.
"""
from omni_flow.control_flow.sdk.graph import (
    BatchingStrategy,
    GlobalParameters,
    KeyedLoadBalance,
    Placeholder,
    Role,
    SessionLoadBalance,
)

kv_cache = GlobalParameters(equivalent="kv_cache")

vision_encoder = Role(launch_order=0)
llm_prefill = Role(launch_order=1, needs_kv_pool_barrier=True)
llm = Role(launch_order=1, needs_kv_pool_barrier=True)
entry = Role(launch_order=2)

input_request = Placeholder()

(
    request_step,
    pad_token_id,
    hash_id,
    image,
    image_url,
    modality_offset,
    modality_source_length,
    full_text_ids,
    modality_count,
    image_count,
    max_new_tokens,
    sampling_params,
    input_extra_infos,
) = entry.parse_request(
    inputs_or=[[input_request]],
    config={
        "join_mode": True,
        "request_parser": {
            "implementation": "deepseek_v41_flash.parse_request",
            "class": "omni_flow.compute_flow.entry.preprocess.runtime.RequestParser",
            "source_role": "llm_prefill",
        },
    },
)

image_emb = vision_encoder.encode(
    load_balance=KeyedLoadBalance(input_key_name="image_url"),
    inputs_or=[[image, image_url, hash_id]],
    batching_strategy=BatchingStrategy.DynamicBatching,
)

(
    prefill_output_text,
    append_input_ids,
    prefill_step,
    prefill_len,
    kv_prefix_len,
    max_new_tokens,
    input_ids,
    hash_ids,
    sampling_params,
    input_extra_infos,
) = llm_prefill.generate(
    config={
        "as_llm_prefill": True,
        "assemble_input": True,
        "output_after_completion": True,
        "terminal_output_fields": {
            "joined_input_ids": "input_ids",
            "joined_hash_ids": "hash_ids",
        },
    },
    global_parameters=[kv_cache],
    load_balance=SessionLoadBalance(),
    inputs_or=[
        [
            image_emb,
            modality_offset,
            modality_source_length,
            pad_token_id,
            hash_id,
        ],
        [
            full_text_ids,
            modality_count,
            image_count,
            request_step,
            max_new_tokens,
            sampling_params,
            input_extra_infos,
        ],
    ],
    activate_by_count={
        "image_emb": image_count,
        "full_text_ids": 1,
    },
    passthrough_keys={"sampling_params": {}, "input_extra_infos": {}},
    output_name_map={
        "output_text": "prefill_output_text",
        "output_tokens": "append_input_ids",
        "step": "prefill_step",
    },
)

output_text, output_tokens, step = llm.generate(
    config={
        "assembled_input_concat_map": {
            "input_ids": ["input_ids", "append_input_ids"],
        }
    },
    global_parameters=[kv_cache],
    load_balance=SessionLoadBalance(),
    inputs_or=[
        [
            input_ids,
            hash_ids,
            append_input_ids,
            prefill_output_text,
            prefill_step,
            prefill_len,
            kv_prefix_len,
            max_new_tokens,
            sampling_params,
            input_extra_infos,
        ],
    ],
)

entry._graph_call(
    name="send_request",
    inputs=[input_request],
    wait_outputs_or=[[output_text, output_tokens, step]],
)
