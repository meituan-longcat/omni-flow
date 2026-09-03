"""HunyuanImage-3 e2e (auto 拆分：LLM / CoT 阶段)

把原 graph_auto.py 的两段流程（LLM AR think→recaption→ratio，再到 diffusion 生图）
拆成两张独立图，由 Entry 编排两个 graph call：本图只跑 **LLM/CoT 阶段**，下游 diffusion
阶段在 graph_auto_dit.py（``name="auto_dit"``）。

与 graph_auto.py 的区别：本图**不挂 diffusion 链路**——cot-rewrite（ratio token →
尺寸解析、CoT/recaption 提取、DiT prompt 重 tokenize）由第二阶段的 LLM
preprocess 完成。因此：
  * parse_request 只绑定 LLM 阶段需要的 9 个字段（同 graph_understand.py），不绑
    full_text_ids / vit_count / vae_count / diffusion_params / gen_rebuild_ctx。
  * llm.generate 的 decode 组**不带** diffusion_params / gen_rebuild_ctx，所以
    generate 命中 ratio token 时后端的 ``_on_trigger_token`` 钩子读不到
    gen_rebuild_ctx → 内联 DiT 重建被跳过（后端有空 ctx 守卫），供第二阶段使用。
  * 没有 diffusion.generate_image / vae.decode 节点。

cot-AR（mode=gen_text + bot_task=think_recaption）的 cond image 走 **joint** 布局
（cond_vae_image + cond_vit_image 邻接），所以本图同 graph_auto.py 一样需要
**vision.encode + vae_encoder.encode 双路**（与 graph_understand.py 一致，
因为 understand 模式不分段）。

整图：
    entry → llm.parse_request ──┬── (text 帧) ────────────────────────────┐
                                ├── (vit 帧 i) ── vision.encode ───────┐  │
                                ├── (vae 帧 i) ── vae_encoder.encode ──┐│
                                └── ...                                ││
                                                                        ↓↓
                                       llm.join_input (写 history_info + mask)
                                                            │
                                                            ↓
                                       llm.generate
                                                  （Entry 转发 output_tokens；auto_dit
                                                    preprocess 解析 ratio 与 cot_text）

本图为引用图，定义图为 graph_auto.py（按变量名跨图绑定）。三/五图通过多次
``--graph-config`` 一起加载，共用同一组 Role + GlobalParameters；同名 interface
跨图按 (role, interface) 去重路由到同一 backend handler。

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
vae_encoder = RoleRef()
vision = RoleRef()
llm = RoleRef()
diffusion = RoleRef()
entry = RoleRef()


history_info = GlobalParametersRef()
kv_cache = GlobalParametersRef()


# ─────────────────────────────────────────────────────────────────────
# Step 1: parse_request — 切分 messages 为 text/image 帧
# 只绑定 LLM 阶段需要的字段（同 graph_understand.py 的 9 元组）。后端在
# cot_ar 分支仍会算出 vit_count / vae_count / gen_rebuild_ctx 等 frame-0 额外
# 字段，但本图不绑定它们——下游没有 diffusion 节点消费，自然丢弃。
# ─────────────────────────────────────────────────────────────────────
input_request = Placeholder()


full_text_ids, modality_offset, modality_source_length, modality_count, request_step, hash_id, pad_token_id, vit_image, vae_image, joint_layout, max_new_tokens, sampling_params, input_extra_infos = (
    llm.parse_request(inputs_or=[[input_request]], config={"join_mode": True})
)


# ─────────────────────────────────────────────────────────────────────
# Step 2: cond image 双路编码 (per-frame)
# cot-AR 的 cond image 走 joint 布局（cond_vae_image + cond_vit_image），故需
# vision.encode + vae_encoder.encode 双路（与 graph_auto.py 一致）。纯 t2i 时无
# image 帧，两路都不会激活。
# ─────────────────────────────────────────────────────────────────────
image_embeds, vit_spatial_shapes = vision.encode(
    inputs_or=[[vit_image]],
    input_name_map={"vit_image": "image"},
    batching_strategy=BatchingStrategy.DynamicBatching,
)


vae_latents, vae_spatial_shapes = vae_encoder.encode(
    inputs_or=[[vae_image]],
    input_name_map={"vae_image": "image"},
    batching_strategy=BatchingStrategy.DynamicBatching,
)


# ─────────────────────────────────────────────────────────────────────
# Step 3: join_input。文本与 separator 在 modeling 内按 mask 做 native lookup。
# ─────────────────────────────────────────────────────────────────────
(prefill_len, only_prefill, joined_max_new_tokens,
 joined_sampling_params, joined_input_extra_infos) = llm.join_input(
    inputs_or=[
        # 同一条件图的 VAE + separator + ViT 必须在一次 prefill 中完成，
        # 保证冷缓存与热缓存都遵循 joint_full attention。
        [hash_id, pad_token_id, modality_offset, modality_source_length,
         image_embeds.attr(device="accelerator"),
         vit_spatial_shapes, joint_layout],
        [hash_id, pad_token_id, modality_offset, modality_source_length,
         vae_latents.attr(device="accelerator"),
         vae_spatial_shapes, joint_layout],
        [full_text_ids, modality_count, request_step, max_new_tokens,
         sampling_params, input_extra_infos],
    ],
    activate_by_count={
        "image_embeds": modality_count,
        "vae_latents": modality_count,
        "full_text_ids": 1,
    },
    global_parameters=[history_info],
    load_balance=SessionLoadBalance(),
    input_name_map={
        "image_embeds": "image_emb",
        "vae_latents": "vae_emb",
    },
    output_name_map={
        "max_new_tokens": "joined_max_new_tokens",
        "sampling_params": "joined_sampling_params",
        "input_extra_infos": "joined_input_extra_infos",
    },
    passthrough_keys={"sampling_params": {}, "input_extra_infos": {}},
)


# ─────────────────────────────────────────────────────────────────────
# Step 5: llm.generate 带 trigger_token_map（来自 config.yaml 的全局配置）。
# 命中 ratio token 时后端 abort。
# 本图保留 decode 的触发行为，但接口改为 prefill_len 输入，不再依赖
# prefix_len/recompute_len/extend_len/only_prefill/need_decode。
# 本图不带 diffusion_params / gen_rebuild_ctx，故后端 ``_on_trigger_token`` 的
# 内联 DiT 重建被空 ctx 守卫跳过；output_tokens 由第二阶段 preprocess 消费。
# ─────────────────────────────────────────────────────────────────────
output_text, output_tokens, step = llm.generate(
    inputs_or=[
        [prefill_len, only_prefill, joined_input_extra_infos],
        [prefill_len, joined_max_new_tokens, joined_sampling_params,
         joined_input_extra_infos],
    ],
    input_name_map={
        "joined_max_new_tokens": "max_new_tokens",
        "joined_sampling_params": "sampling_params",
        "joined_input_extra_infos": "input_extra_infos",
    },
    global_parameters=[history_info, kv_cache],
    load_balance=SessionLoadBalance(),
)


# ─────────────────────────────────────────────────────────────────────
# graph_call 入口
# wait_outputs **只**带每帧都产出的字段 [output_text, output_tokens, step]
# （同 graph_understand.py），让 entry 能逐帧流式拿到 AR 文本。
#
# **不**带 to_diffusion：它只在末尾 trigger 命中帧 yield 一次，而框架的
# wait-join 是 per-frame AND——若 wait_outputs 含一个"只在末帧出现"的字段，
# 中间帧（只有 text/tokens/step）凑不齐这组就不 fire wait sink，整段文本被
# 压到末帧才一次性吐出（曾现象：entry 收不到逐帧 text，done 时才拿到全部）。
# generate callback 可能批量携带 ratio token 之后已采样的普通 token，entry 不能
# 使用 output_tokens 末元素。entry 只按发布 checkpoint 的 ratio-token 词表切片
# 判断是否进入第二阶段；具体尺寸映射与 CoT 解码由 auto_dit 的 LLM preprocess 完成。
# ─────────────────────────────────────────────────────────────────────
entry._graph_call(
    name="auto_llm",
    inputs=[input_request],
    wait_outputs=[output_text, output_tokens, step],
)


# 不显式定义 graph：parser 会自动扫描模块顶层的 RoleRef / GlobalParametersRef 组装。
