"""Shared stateless UND-prefix fragment for Cosmos3 generator graphs."""

from omni_flow.control_flow.graph.graph_define import SessionLoadBalance


def build_generator_prefix(llm, input_request, kv_cache):
    """Parse one request and publish its positive UND K/V exactly once."""

    (
        positive_input_ids,
        negative_input_ids,
        condition_video,
        condition_video_count,
        condition_action,
        diffusion_params,
        decode_context,
    ) = llm.parse_request(inputs_or=[[input_request]])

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
        config={"as_llm_prefill": True},
        global_parameters=[kv_cache],
        load_balance=SessionLoadBalance(),
    )
    return (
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
