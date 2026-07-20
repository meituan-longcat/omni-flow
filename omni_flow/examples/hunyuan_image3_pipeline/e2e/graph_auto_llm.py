"""HunyuanImage-3 e2e (auto 拆分：LLM / CoT 阶段)

把原 graph_auto.py 的两段流程（LLM AR think→recaption→ratio，再到 diffusion 生图）
拆成两张独立图，由 entry 端两步派发：本图只跑 **LLM/CoT 阶段**，下游 diffusion
阶段在 graph_auto_dit.py（``name="auto_dit"``）。

与 graph_auto.py 的区别：本图**不挂 diffusion 链路**——cot-rewrite（ratio token →
尺寸解析、CoT/recaption 提取、DiT prompt 重 tokenize）全部上移到 entry 层（参
entry._dispatch_auto_split）。因此：
  * parse_request 只绑定 LLM 阶段需要的 9 个字段（同 graph_understand.py），不绑
    full_text_ids / vit_count / vae_count / diffusion_params / gen_rebuild_ctx。
  * llm.generate 的 decode 组**不带** diffusion_params / gen_rebuild_ctx，所以
    generate 命中 ratio token 时后端的 ``_on_trigger_token`` 钩子读不到
    gen_rebuild_ctx → 内联 DiT 重建被跳过（后端有空 ctx 守卫），供 entry 读取。
  * 没有 diffusion.generate_image / vae.decode 节点。

cot-AR（mode=gen_text + bot_task=think_recaption）的 cond image 走 **joint** 布局
（cond_vae_image + cond_vit_image 邻接），所以本图同 graph_auto.py 一样需要
**vision.encode + vae.encode 双路**（graph_understand.py 只有 vit 单路，
因为 understand 模式不分段）。

整图：
    entry → llm.parse_request ──┬── (text 帧) ────────────────────────────┐
                                ├── (vit 帧 i) ── vision.encode ───────┐  │
                                ├── (vae 帧 i) ── vae.encode ──┐│
                                └── ...                                ││
                                                                        ↓↓
                                       llm.get_embedding (合并 image_embeds)
                                                            │
                                                            ↓
                                       llm.prefix_matching (写 history_info)
                                                            │
                                                            ↓
                                       llm.generate 
                                                  （entry 读 output_tokens + to_diffusion，
                                                    解析 ratio→size + cot_text，再派发 auto_dit）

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


request_step, text_ids, hash_id, pad_token_id, vit_image, vae_image, max_new_tokens, sampling_params, input_extra_infos = (
    llm.parse_request(inputs_or=[[input_request]])
)


# ─────────────────────────────────────────────────────────────────────
# Step 2: cond image 双路编码 (per-frame)
# cot-AR 的 cond image 走 joint 布局（cond_vae_image + cond_vit_image），故需
# vision.encode + vae.encode 双路（与 graph_auto.py 一致）。纯 t2i 时无
# image 帧，两路都不会激活。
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
# Step 3: get_embedding —— 只 lookup per-frame text_emb 喂 prefix_matching。
# ─────────────────────────────────────────────────────────────────────
text_emb = llm.embedding_lookup(
    inputs=[text_ids],
    batching_strategy=BatchingStrategy.DynamicBatching,
)


# ─────────────────────────────────────────────────────────────────────
# Step 4: prefix_matching
# ─────────────────────────────────────────────────────────────────────
prefix_len, recompute_len, extend_len, only_prefill, need_decode = llm.prefix_matching(
    inputs_or=[
        [request_step],
        [text_ids, text_emb, max_new_tokens],
        # vit 帧：vision.encode 出的 image_embeds + vit_spatial_shapes
        [hash_id, pad_token_id, image_embeds, vit_spatial_shapes, max_new_tokens],
        # vae 帧：vae.encode 出的 vae_latents + vae_spatial_shapes
        [hash_id, pad_token_id, vae_latents, vae_spatial_shapes, max_new_tokens],
    ],
    global_parameters=[history_info, kv_cache],
    load_balance=SessionLoadBalance(),
    input_name_map={
        "image_embeds": "image_emb",
        "vae_latents": "vae_emb",
    },
)


# ─────────────────────────────────────────────────────────────────────
# Step 5: llm.generate 带 trigger_token_map（来自 config.yaml 的全局配置）。
# 命中 ratio token 时后端 abort。
# 本图的 generate decode 组**不带** diffusion_params / gen_rebuild_ctx，故后端
# ``_on_trigger_token`` 的内联 DiT 重建被空 ctx 守卫跳过——cot-rewrite 由 entry
# 端做（_dispatch_auto_split 读 output_tokens  后解析尺寸 + cot_text）。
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
# wait_outputs **只**带每帧都产出的字段 [output_text, output_tokens, step]
# （同 graph_understand.py），让 entry 能逐帧流式拿到 AR 文本。
#
# **不**带 to_diffusion：它只在末尾 trigger 命中帧 yield 一次，而框架的
# wait-join 是 per-frame AND——若 wait_outputs 含一个"只在末帧出现"的字段，
# 中间帧（只有 text/tokens/step）凑不齐这组就不 fire wait sink，整段文本被
# 压到末帧才一次性吐出（曾现象：entry 收不到逐帧 text，done 时才拿到全部）。
# entry 侧 ratio token 改用 output_tokens 末元素回退（cot_tokens[-1] = 命中的
# ratio token id，generate 在 trigger token 上 abort 并把它 append 进
# full_output_tokens），精度等价、且不破坏流式。
# ─────────────────────────────────────────────────────────────────────
entry._graph_call(
    name="auto_llm",
    inputs=[input_request],
    wait_outputs=[output_text, output_tokens, step],
)


# 不显式定义 graph：parser 会自动扫描模块顶层的 RoleRef / GlobalParametersRef 组装。
