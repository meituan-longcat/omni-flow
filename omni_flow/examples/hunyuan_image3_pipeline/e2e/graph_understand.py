"""HunyuanImage-3 e2e (纯理解分支)

只走 LLM AR 解码，不挂 diffusion / vae.decode 路径——TI2T / 多模态
理解请求落这条图。

cond image 同时经 ``vision.encode`` 出 ViT image_embeds 与 ``vae_encoder.encode``
出 VAE vae_latents，两路 token 一起喂给 LLM（官方 ``cond_image_type=vae_vit``
契约）。理解路径的 tokenize（``tokenize_for_understand``）为每张 cond image
产 ``cond_vae_image`` + ``cond_vit_image`` 两段，parse_request 据此 fan-out
出 vae 帧与 vit 帧，分别由 vae / vision Role 编码，generate 一次组装
完整 token 序列并写进 KV。

整图：
    entry → entry.parse_request ──┬── (text 帧) ─────────────────────┐
                                │                                   │
                                ├── (vit 帧 i) ── vision.encode ────┤
                                ├── (vae 帧 i) ── vae_encoder.encode ───┤
                                └── ...                              │
                                                                     ↓
                                       llm.generate (kv_cache + mask)
                                                    │
                                                    ↓
                                       llm.generate → output_text / output_tokens

本图与 graph_auto.py / graph_generate.py 一同加载（三次 ``--graph-config``），
共用同一组 Role + GlobalParameters；同名 interface 跨图按 (role, interface)
去重路由到同一 backend handler。

launch_order
------------
- vae=0 / vision=0 / llm=1 / diffusion=1
- entry=2
"""

from omni_flow.control_flow.sdk.graph import KeyedLoadBalance, BatchingStrategy, GlobalParametersRef, SessionLoadBalance, Placeholder, RoleRef

# ── Roles ────────────────────────────────────────────────────────────
# 本图为引用图，定义图为 graph_auto.py（按变量名跨图绑定）。
# launch_order / needs_kv_pool_barrier 等定义信息从 graph_auto.py 取。
vae = RoleRef()
vae_encoder = RoleRef()
vision = RoleRef()
llm = RoleRef()
diffusion = RoleRef()
entry = RoleRef()


kv_cache = GlobalParametersRef()


# ─────────────────────────────────────────────────────────────────────
# Step 1: parse_request — 切分 messages 为 text/image 帧
# ─────────────────────────────────────────────────────────────────────
input_request = Placeholder()


(
    full_text_ids,
    modality_offset,
    modality_source_length,
    modality_count,
    request_step,
    hash_id,
    pad_token_id,
    vit_image,
    vae_image,
    joint_layout,
    max_new_tokens,
    sampling_params,
    input_extra_infos,
) = entry.parse_request(
    inputs_or=[[input_request]],
    config={
        "join_mode": True,
        "request_parser": {
            "class": (
                "omni_flow.examples.hunyuan_image3_pipeline.role_impl."
                "hunyuan_image3_llm_request.HunyuanImage3RequestParser"
            ),
            "source_role": "llm",
                "implementation": "hunyuan.parse_request",
        },
    },
)

# ─────────────────────────────────────────────────────────────────────
# Step 2: cond image 双路编码 (per-frame)
# understand 路径的 tokenize（tokenize_for_understand，cond_image_type=vae_vit）
# 为每张 cond image 产**一段 cond_joint_image**（vae 区 + 中段 sep + vit 区），
# parse_request 据此发**一帧**，同时携带 vit_image / vae_image 双路
# placeholder（菱形 fan-out 到 vision / vae，共享该帧 activation）；固定的
# <joint_img_sep> 作为普通 token，由 LLM modeling 在非多模态 mask 位置 lookup。
# ─────────────────────────────────────────────────────────────────────
image_embeds, vit_spatial_shapes = vision.encode(
    load_balance=KeyedLoadBalance(input_key_name="hash_id"),
    inputs_or=[[vit_image, hash_id]],
    input_name_map={"vit_image": "image"},
    batching_strategy=BatchingStrategy.DynamicBatching,
)


vae_latents, vae_spatial_shapes = vae_encoder.encode(
    load_balance=KeyedLoadBalance(input_key_name="hash_id"),
    inputs_or=[[vae_image, hash_id]],
    input_name_map={"vae_image": "image"},
    batching_strategy=BatchingStrategy.DynamicBatching,
)


# ─────────────────────────────────────────────────────────────────────
# Step 5: 理解 LLM AR
# 不带 trigger_token_map（auto 图才需要）；按 prefill_len + 采样参数直接解码。
# ─────────────────────────────────────────────────────────────────────
output_text, output_tokens, step = llm.generate(
    global_parameters=[kv_cache],
    load_balance=SessionLoadBalance(),
    inputs_or=[
        [
            hash_id,
            pad_token_id,
            modality_offset,
            modality_source_length,
            image_embeds,
            vit_spatial_shapes,
            joint_layout,
        ],
        [
            hash_id,
            pad_token_id,
            modality_offset,
            modality_source_length,
            vae_latents,
            vae_spatial_shapes,
            joint_layout,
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
        "image_embeds": modality_count,
        "vae_latents": modality_count,
        "full_text_ids": 1,
    },
    input_name_map={"image_embeds": "image_emb", "vae_latents": "vae_emb"},
    passthrough_keys={"sampling_params": {}, "input_extra_infos": {}},
    config={"assemble_input": True},
)


# ─────────────────────────────────────────────────────────────────────
# graph_call 入口
# ─────────────────────────────────────────────────────────────────────
entry._graph_call(
    name="understand",
    inputs=[input_request],
    wait_outputs=[output_text, output_tokens, step],
    # finish_flags=[finish],
)


# 不显式定义 graph：parser 会自动扫描模块顶层的 RoleRef / GlobalParametersRef 组装。
