"""Shared stateless UND-prefix fragment for Cosmos3 generator graphs."""

from omni_flow.control_flow.sdk.graph import SessionLoadBalance


def build_generator_prefix(entry, llm, input_request, kv_cache):
    """Parse one request and publish its positive UND K/V exactly once."""

    (
        positive_input_ids,
        negative_input_ids,
        hash_id,
        condition_video,
        condition_video_count,
        condition_action,
        diffusion_params,
        decode_context,
    ) = entry.parse_request(
        inputs_or=[[input_request]],
        config={"join_mode": True, "request_parser": {
            "implementation": "cosmos3.parse_request",
            "class": "omni_flow.examples.cosmos3.role_impl.llm_request.Cosmos3RequestParser",
            "source_role": "llm",
        }},
    )

    (
        prefix_kv_len,
        llm_diffusion_params,
        llm_decode_context,
        prefix_hash_ids,
        negative_input_ids_after_prefill,
    ) = llm.generate(
        inputs_or=[
            [
                positive_input_ids,
                negative_input_ids,
                diffusion_params,
                decode_context,
            ]
        ],
        input_name_map={"positive_input_ids": "joined_input_ids"},
        output_name_map={
            "kv_prefix_len": "prefix_kv_len",
            "diffusion_params": "llm_diffusion_params",
            "decode_context": "llm_decode_context",
            "prefix_hash_ids": "prefix_hash_ids",
            "negative_input_ids": "negative_input_ids_after_prefill",
        },
        config={
            "as_llm_prefill": True, "only_prefill": True, "kv_prefix_len": 0,
            "assembled_input_name_map": {
                "joined_input_ids": "sequence_input_ids",
                "joined_hash_ids": "sequence_hash_ids",
            },
        },
        global_parameters=[kv_cache],
        load_balance=SessionLoadBalance(),
    )
    return (
        hash_id,
        condition_video,
        condition_video_count,
        condition_action,
        diffusion_params,
        prefix_kv_len,
        llm_diffusion_params,
        llm_decode_context,
        prefix_hash_ids,
        negative_input_ids_after_prefill,
    )


__all__ = ["build_generator_prefix"]
