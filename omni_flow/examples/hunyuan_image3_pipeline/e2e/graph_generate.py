"""HunyuanImage-3 e2e (entry 直发生图分支)

Pure t2i / ti2i 直发路径——不进 LLM AR、不写 history。Entry 转发原始
请求，由 LLM preprocess 将对话准备为 ``bot_task=image`` 后由本图
直接走 parse_request → (可选 cond image 编码) → diffusion.generate_image
→ vae.decode 返回图。

整图：
    entry → entry.parse_request ──┬── (text 帧) ──────────────────┐
                                │                                │
                                ├── (image 帧 i) ─┬─ vision.encode ─┐
                                │                 └─ vae_encoder.encode ─┐
                                └── ...                            ││
                                                                    ↓↓
                                       diffusion native lookup + cond-image overlay
                                                            │
                                                            ↓
                                       diffusion.generate_image
                                                            │
                                                            ↓
                                       vae.decode → image_b64

本图与 graph_understand.py / graph_auto.py 一同加载（三次
``--graph-config``），共用同一组 Role + GlobalParameters。
framework 的 multi-graph 一致性校验允许同名 interface 跨图共用
（视为指向同一 backend handler），所以这里直接复用原 interface 名。

激活方式：``graph_call(name="generate")`` 本身就是这张图唯一的入口，
graph_call 入参 ``input_request`` 注入后 parse_request 链路自然往下流，
diffusion.generate_image 在 ``text_ids/text_emb/sampling_params`` 
字段（auto 图才需要它，因为 LLM AR 中途条件性 yield）。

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


# 与 graph_auto.py 共享同一份 GlobalParameters。本图不读写
# kv_cache，按需 Ref 即可。
kv_cache = GlobalParametersRef()


# ─────────────────────────────────────────────────────────────────────
# Step 1: parse_request — 切分 messages 为 text/image 帧
# ─────────────────────────────────────────────────────────────────────
input_request = Placeholder()


(
    request_step, text_ids, hash_id, pad_token_id, vit_image, vae_image,
    sampling_params, diffusion_params, full_text_ids, prompt_uncond_input_ids,
) = ( #max_new_tokens,  vit_count, vae_count
    entry.parse_request(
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
)
# ``prompt_uncond_input_ids``：CFG=2 时 SglangBackend gen_image tokenize
# 同时产出 cond + uncond 两 row，preprocess 在第 0 帧把 uncond row 作为
# 独立字段 yield（cfg=1 时不出现）。下游 diffusion modeling 对
# cond / uncond 的非多模态 token 分别执行 native embedding lookup，然后在
# 条件图 ``<img>`` 位置覆盖 encoder rows；不再存在独立 embedding Role 阶段。
# ``vit_count`` / ``vae_count``：parse_request 在帧 1 yield 出来的 cond image
# 数量标量（t2i 时 0、ti2i 时按 cond_vit_image / cond_vae_image run 数量）。
# 给 diffusion.generate_image 当 activate_by_count 阈值，让 t2i / ti2i 走同
# 一份 inputs_or（OR-AND 分支）+ 同一份 activate_by_count（数量阈值闸门）。
# ``full_text_ids``：preprocess.parse_request 在 frame 0 一次性 yield 出
# 整段 chat-template 渲染后的 prompt id 序列（包括 user prompt 前缀 +
# gen-image 占位 run + trailing），与 HF baseline ``output.tokens``
# 形状对齐——单条完整 token 序列，不分 run。下游 diffusion 整段消费。
# 其他 role（vision.encode 等）不订阅这个字段，自然不感知。


# ─────────────────────────────────────────────────────────────────────
# Step 2: cond image 双路编码（per帧；纯 t2i 时无 image 帧，两路
# Role 都不会激活）。parse_request 已经把 cond image 拆成 vae 帧 + vit
# 帧（HunyuanImage-3 cond_joint_image 的 chat-template 顺序），分别走
# vae_encoder.encode / vision.encode。
# vit/vae_spatial_shapes（每图 (token_h, token_w)）随 embeds 一起下发到
# diffusion.generate_image：本图整段重算，条件图 <img> 在 DiT input_ids
# 内，DiT forward 需要每图 grid 才能按 HF build_2d_rope 给条件图 vae
# token 铺 2-D mRoPE（否则退化成 1-D 文本位置 → 细节马赛克）。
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
# Step 3: 生图。Diffusion V2 backbone 在 modeling.forward 内对普通 token
# 做 native embedding lookup；条件图仍由 encoder rows 注入。
# ─────────────────────────────────────────────────────────────────────
latent_handle, latents_summary, latents = diffusion.generate_image(
    inputs_or=[
        [full_text_ids],
        [prompt_uncond_input_ids],
        [image_embeds, vit_spatial_shapes],
        [vae_latents, vae_spatial_shapes],
        [diffusion_params],
    ],
    activate_by_count={
        "full_text_ids": 1,
        "prompt_uncond_input_ids": 1,
        "diffusion_params": 1,
        "image_embeds": 0,
        "vae_latents": 0,
    },
    input_name_map={
        "full_text_ids": "cond_input_ids",
    },
    load_balance=SessionLoadBalance(),
    global_parameters=[kv_cache],
)


image_b64 = vae.decode(
    inputs=[latent_handle, latents],
    batching_strategy=BatchingStrategy.DynamicBatching,
)


# ─────────────────────────────────────────────────────────────────────
# graph_call 入口
# ─────────────────────────────────────────────────────────────────────
entry._graph_call(
    name="generate",
    inputs=[input_request],
    wait_outputs=[image_b64, latents_summary],
)


# 不显式定义 graph：parser 会自动扫描模块顶层的 RoleRef / GlobalParametersRef 组装。
