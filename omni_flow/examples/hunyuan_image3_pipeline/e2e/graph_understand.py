"""HunyuanImage-3 e2e (纯理解分支)

只走 LLM AR 解码，不挂 diffusion / vae.decode 路径——TI2T / 多模态
理解请求落这条图。

cond image 同时经 ``vision.encode`` 出 ViT image_embeds 与 ``vae.encode``
出 VAE vae_latents，两路 token 一起喂给 LLM（官方 ``cond_image_type=vae_vit``
契约）。理解路径的 tokenize（``tokenize_for_understand``）为每张 cond image
产 ``cond_vae_image`` + ``cond_vit_image`` 两段，parse_request 据此 fan-out
出 vae 帧与 vit 帧，分别由 vae / vision Role 编码，prefix_matching 端
按各自独立 OR-group 写进 KV。

整图：
    entry → llm.parse_request ──┬── (text 帧) ─────────────────────┐
                                │                                   │
                                ├── (vit 帧 i) ── vision.encode ────┤
                                ├── (vae 帧 i) ── vae.encode ───┤
                                └── ...                              │
                                                                     ↓
                                       llm.get_embedding (合并 image_embeds)
                                                    │
                                                    ↓
                                       llm.prefix_matching (写 history_info)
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
from omni_flow.control_flow.graph.graph_define import (
    BatchingStrategy,
    GlobalParametersRef,
    SessionLoadBalance,
    Placeholder,
    RoleRef,
)


# ── Roles ────────────────────────────────────────────────────────────
# 本图为引用图，定义图为 graph_auto.py（按变量名跨图绑定）。
# launch_order / needs_kv_pool_barrier 等定义信息从 graph_auto.py 取。
vae = RoleRef()
vision = RoleRef()
llm = RoleRef()
diffusion = RoleRef()
entry = RoleRef()


history_info = GlobalParametersRef()
kv_cache = GlobalParametersRef()


# ─────────────────────────────────────────────────────────────────────
# Step 1: parse_request — 切分 messages 为 text/image 帧
# ─────────────────────────────────────────────────────────────────────
input_request = Placeholder()


request_step, text_ids, hash_id, pad_token_id, vit_image, vae_image, joint_sep_ids, joint_layout, max_new_tokens, sampling_params, input_extra_infos = (
    llm.parse_request(inputs_or=[[input_request]])
)

# ─────────────────────────────────────────────────────────────────────
# Step 2: cond image 双路编码 (per-frame)
# understand 路径的 tokenize（tokenize_for_understand，cond_image_type=vae_vit）
# 为每张 cond image 产**一段 cond_joint_image**（vae 区 + 中段 sep + vit 区），
# parse_request 据此发**一帧**，同时携带 vit_image / vae_image / joint_sep_ids
# 三路 placeholder（菱形 fan-out 到 vision / vae / get_embedding_sep，共享
# 该帧 activation，故下游 prefix_matching 把三路输出 join 进同一 invocation）。
# ─────────────────────────────────────────────────────────────────────
image_embeds, vit_spatial_shapes = vision.encode(
    inputs_or=[[vit_image]],
    input_name_map={"vit_image": "image"},
)


vae_latents, vae_spatial_shapes = vae.encode(
    inputs_or=[[vae_image]],
    input_name_map={"vae_image": "image"},
)


# ─────────────────────────────────────────────────────────────────────
# Step 3: get_embedding
# ─────────────────────────────────────────────────────────────────────
text_emb = llm.embedding_lookup(
    inputs=[text_ids],
    batching_strategy=BatchingStrategy.DynamicBatching,
)


# cond image 的"中段文本"（<joint_img_sep> + vit meta token）embedding。
# 单独用 get_embedding_sep 别名节点（逻辑同 get_embedding，仅为独立 NodeKey），
# 让 sep_emb 经 joint prefix_matching 组消费，而不与 head/tail text 帧的
# get_embedding(text_ids) 塌缩成同一节点 / 抢同一 text_emb 边。
sep_emb = llm.get_embedding_sep(
    inputs=[joint_sep_ids],
    input_name_map={"joint_sep_ids": "text_ids"},
)


# ─────────────────────────────────────────────────────────────────────
# Step 4: prefix_matching
# 一张 cond image 的 vae 区 + 中段 sep + vit 区 现在是**同一帧**（parse_request
# 发 cond_joint_image 单帧），三路 encoder 输出（vae_latents / image_embeds /
# sep_emb）共享该帧 activation → 落进**同一个** OR-group → prefix_matching
# 一次 invocation 把三段按 vae→sep→vit 顺序写连续页 → generate 一次 prefill
# （一个 extend-batch）→ triton joint_full custom_mask 让 vae↔vit 双向。
# 多张 cond image 仍是各自独立的 joint 帧/组，绝不跨图合并。
# ─────────────────────────────────────────────────────────────────────
prefix_len, recompute_len, extend_len, only_prefill, need_decode = llm.prefix_matching(
    inputs_or=[
        [request_step],
        [text_ids, text_emb, max_new_tokens],
        # joint cond image 帧：vae + vit + 中段 sep 全在一个组里。
        [hash_id, pad_token_id, image_embeds, vit_spatial_shapes,
         vae_latents, vae_spatial_shapes, sep_emb, joint_sep_ids,
         joint_layout, max_new_tokens],
    ],
    global_parameters=[history_info, kv_cache],
    load_balance=SessionLoadBalance(),
    input_name_map={
        "image_embeds": "image_emb",
        "vae_latents": "vae_emb",
    },
)


# ─────────────────────────────────────────────────────────────────────
# Step 5: 理解 LLM AR
# 不带 trigger_token_map（auto 图才需要）；llm.generate 不会 yield
# ─────────────────────────────────────────────────────────────────────
output_text, output_tokens, step = llm.generate(
    inputs_or=[
        [prefix_len, recompute_len, input_extra_infos],
        [prefix_len, extend_len, only_prefill, sampling_params, input_extra_infos],
        [prefix_len, extend_len, need_decode, max_new_tokens, sampling_params, input_extra_infos],
    ],
    global_parameters=[history_info, kv_cache],
    load_balance=SessionLoadBalance(),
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
