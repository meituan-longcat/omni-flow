"""LlamaMoE-ASR history graph with persistent history and global KV.

The audio placeholder in ``full_text_ids`` is replaced by the variable-length
embedding returned by ``audio_encoder``. ``join_input`` persists the assembled
sequence in ``history_info``; audio hashes are matched through the global KV
pool rather than SGLang's token-ID radix cache.
"""

from omni_flow.control_flow.graph.graph_define import (
    BatchingStrategy,
    Placeholder,
    GlobalParameters,
    Role,
    SessionLoadBalance,
)


history_info = GlobalParameters()
kv_cache = GlobalParameters(equivalent="kv_cache", recomputable=True)

llm = Role(launch_order=0)
audio_encoder = Role(launch_order=1)
entry = Role(launch_order=2)

input_request = Placeholder()

(
    request_step,
    pad_token_id,
    hash_id,
    audio,
    modality_offset,
    modality_source_length,
    full_text_ids,
    modality_count,
    max_new_tokens,
    sampling_params,
    input_extra_infos,
) = llm.parse_request(
    inputs_or=[[input_request]],
    config={"join_mode": True},
)

modality_emb = audio_encoder.encode(
    inputs=[audio], output_name_map={"audio_emb": "modality_emb"},
    batching_strategy=BatchingStrategy.DynamicBatching,   
)

(
    joined_input_ids,
    joined_hash_ids,
    joined_emb,
    joined_modality_mask,
    prefill_len,
    only_prefill,
    need_decode,
    joined_max_new_tokens,
    joined_sampling_params,
    joined_input_extra_infos,
) = llm.join_input(
    inputs_or=[
        [
            modality_emb,
            modality_offset,
            modality_source_length,
            pad_token_id,
            hash_id,
        ],
        [
            full_text_ids,
            modality_count,
            request_step,
            max_new_tokens,
            sampling_params,
            input_extra_infos,
        ],
    ],
    activate_by_count={
        "modality_emb": modality_count,
        "full_text_ids": 1,
    },
    global_parameters=[history_info],
    load_balance=SessionLoadBalance(),
    passthrough_keys={
        "sampling_params": {},
        "input_extra_infos": {},
    },
    output_name_map={
        "max_new_tokens": "joined_max_new_tokens",
        "sampling_params": "joined_sampling_params",
        "input_extra_infos": "joined_input_extra_infos",
    },
)

output_text, output_tokens, step = llm.generate(
    inputs_or=[
        [
            prefill_len,
            joined_input_ids,
            joined_hash_ids,
            joined_emb,
            joined_max_new_tokens,
            joined_sampling_params,
            joined_input_extra_infos,
        ],
        [
            prefill_len,
            joined_input_ids,
            joined_hash_ids,
            joined_emb,
            only_prefill,
            joined_input_extra_infos,
        ],
    ],
    input_name_map={
        "joined_max_new_tokens": "max_new_tokens",
        "joined_sampling_params": "sampling_params",
        "joined_input_extra_infos": "input_extra_infos",
    },
    global_parameters=[history_info, kv_cache],
    load_balance=SessionLoadBalance(),
)

entry._graph_call(
    name="send_request",
    inputs=[input_request],
    wait_outputs=[output_text, output_tokens, step],
)
