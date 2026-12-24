"""Three-role diffusion graph.

    diffusion.parse_request    (parses OpenAI ``messages``, slices into
                                run frames; no history_info access)
        ↓
    text_encoder.encode_prompt (publishes prompt_embeds_* + pooled_* to
                                RequestCache; passes sampling/input JSON)
        ↓
    diffusion.merge_input      (history rollback + append only;
                                emits ``prefill_len``; no kv access)
        ↓
    diffusion.generate         (denoise loop; current path keeps existing
                                real dataflow and does not consume merge output)
        ↓
    decoder.decode             (VAE decode, save PNG, yield path)

Note: diffusion does NOT support recompute (Plan A). If KV slots get
out of sync with ``history_info``, ``diffusion.generate`` raises and
the request fails fast.
"""

from omni_flow.control_flow.graph.graph_define import (
    BatchingStrategy,
    Role,
    Graph,
    Placeholder,
    GlobalParameters,
    SessionLoadBalance,
)


history_info = GlobalParameters()
kv_cache = GlobalParameters()

text_encoder = Role(launch_order=0)
diffusion = Role(launch_order=0)
decoder = Role(launch_order=0)
entry = Role(launch_order=1)

input_request = Placeholder()

# ── parse_request ──────────────────────────────────────────────────────
# 仅做请求解析：messages → prompt_ids → run 帧。不读 history_info。
# 控制字段仍由 parse_request 输出并直连 generate：sampling_params /
# input_extra_infos（diffusion 真实路径会在 generate 内 json.loads 使用）。
request_step, hash_id, text_ids, max_new_tokens, sampling_params, input_extra_infos, prompt = diffusion.parse_request(
    inputs_or=[[input_request]],
)

# ── encode_prompt ──────────────────────────────────────────────────────
# TextEncodingStage runs in-process; prompt_embeds_clip / prompt_embeds_t5
# / pooled_embeds_clip are published to RequestCache so the graph DSL
# only forwards their handles.
(
    prompt_handle,
    prompt_embeds_clip,
    prompt_embeds_t5,
    pooled_embeds_clip,
) = text_encoder.encode_prompt(
    inputs=[prompt, sampling_params, input_extra_infos],
    batching_strategy=BatchingStrategy.DynamicBatching,
    load_balance=SessionLoadBalance(),
    output_name_map={
        # text_encoder 内部仍以 sampling_params / input_extra_infos 名字写出，
        # 这里 alias 避免与 parse_request 的同名出口在图里重复登记。
        "sampling_params": "encoded_sampling_params",
        "input_extra_infos": "encoded_input_extra_infos",
    },
)

# ── merge_input ────────────────────────────────────────────────────────
# 新契约：merge_input 只做 history 合并/回滚并输出 prefill_len，不访问 kv_cache。
# 因此 global_parameters 仅传 history_info。
prefill_len = diffusion.merge_input(
    inputs_or=[
        [request_step],
        [text_ids],
    ],
    global_parameters=[history_info],
    load_balance=SessionLoadBalance(),
)

# ── generate ───────────────────────────────────────────────────────────
# diffusion 当前 generate 路径按现有真实数据流消费 prompt embedding + 控制字段。
# 这里不强行把 prefill_len 接入 generate，避免凭空改坏 diffusion 侧行为。
_ = prefill_len
latent_handle, latents = diffusion.generate(
    inputs=[
        prompt_handle,
        prompt_embeds_clip,
        prompt_embeds_t5,
        pooled_embeds_clip,
        sampling_params,
        input_extra_infos,
    ],
    global_parameters=[history_info, kv_cache],
    load_balance=SessionLoadBalance(),
    input_name_map={
        # 还原成 generate 内部期望的 key（json.loads sampling_params /
        # input_extra_infos 取 height/width/seed/num_inference_steps）。
        "encoded_sampling_params": "sampling_params",
        "encoded_input_extra_infos": "input_extra_infos",
    },
)

# decode 保持原有真实数据流：只消费 diffusion.generate 的输出。
image_b64 = decoder.decode(
    inputs=[latent_handle, latents],
    global_parameters=[history_info],
    load_balance=SessionLoadBalance(),
)

entry._graph_call(
    name="send_request",
    inputs=[input_request],
    wait_outputs=[image_b64],
)
