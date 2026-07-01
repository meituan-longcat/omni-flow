"""Three-role diffusion graph.

    diffusion.parse_request    (parses OpenAI ``messages``, slices into
                                run frames; **no** history_info access)
        ↓
    text_encoder.encode_prompt (publishes prompt_embeds_* + pooled_* to
                                RequestCache; passes sampling_params /
                                input_extra_infos JSON through unchanged)
        ↓
    diffusion.prefix_matching  (KV-cache prefix match + page write;
                                emits {prefix_len, recompute_len, extend_len})
        ↓
    diffusion.generate         (alloc kv_cache slots, denoise loop,
                                publish latents to RequestCache)
        ↓
    decoder.decode             (VAE decode, save PNG, yield path)

Note: diffusion does NOT support recompute (Plan A). If KV slots get
out of sync with ``history_info``, ``diffusion.generate`` raises and
the request fails fast — see the validation in
``DiffusionSglangBackend.generate``. Sessions should either go through
a full restart (clears MM history_info) or stay confined to a single
diffusion role lifetime.

height / width 走 ``input_extra_infos``；num_inference_steps / seed 走
``sampling_params``。这两个 JSON 字段从 parse_request 一路透传到
encode_prompt 与 generate，generate 内部 ``json.loads`` 取值。
"""

from omni_flow.control_flow.graph.graph_define import (
    Role, Graph,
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
# 仅做请求解析：messages → prompt_ids → run 帧。不读 history_info、不算
# prefix_len。每帧字段：{request_step, hash_id, text_ids, sampling_params,
# input_extra_infos, max_new_tokens, prompt}（diffusion 子类额外加
# ``prompt`` 透传字段，下游 text_encoder 直接读）。
request_step, hash_id, text_ids, max_new_tokens, sampling_params, input_extra_infos, prompt = diffusion.parse_request(
    inputs_or=[[input_request]],
)

# ── encode_prompt ──────────────────────────────────────────────────────
# TextEncodingStage runs in-process; prompt_embeds_clip / prompt_embeds_t5
# / pooled_embeds_clip are published to RequestCache so the graph DSL
# only forwards their handles. sampling_params / input_extra_infos 透传。
(
    prompt_handle,
    prompt_embeds_clip,
    prompt_embeds_t5,
    pooled_embeds_clip,
) = text_encoder.encode_prompt(
    inputs=[prompt, sampling_params, input_extra_infos],
    load_balance=SessionLoadBalance(),
    output_name_map={
        # text_encoder 内部仍以 sampling_params / input_extra_infos 名字写出，
        # 这里 alias 避免与 parse_request 的同名出口在图里重复登记。
        "sampling_params": "encoded_sampling_params",
        "input_extra_infos": "encoded_input_extra_infos",
    },
)

# ── prefix_matching ────────────────────────────────────────────────────
# DiffusionSglangBackend 设了 ``_emit_recompute_frame=False``，因此 mixin
# 不会单发一帧 recompute；返回值仍然包含 recompute_len（=0 时下游忽略，
# !=0 时 ``diffusion.generate`` 走 Plan A raise）。
prefix_len, extend_len = diffusion.prefix_matching( #recompute_len, 
    inputs_or=[
        [request_step],
        [text_ids],
    ],
    global_parameters=[history_info, kv_cache],
    load_balance=SessionLoadBalance(),
)

# ── generate ───────────────────────────────────────────────────────────
# 把 prefix_len / extend_len / recompute_len 一并入参；generate 内部 raise
# on mismatch。height/width/seed/num_inference_steps 通过 sampling_params
# + input_extra_infos JSON 透传，generate 自行 json.loads 取值。
latent_handle, latents = diffusion.generate(
    inputs=[
        prompt_handle,
        prompt_embeds_clip,
        prompt_embeds_t5,
        pooled_embeds_clip,
        sampling_params,
        input_extra_infos,
        prefix_len,
        extend_len,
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

# ── decode ─────────────────────────────────────────────────────────────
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
