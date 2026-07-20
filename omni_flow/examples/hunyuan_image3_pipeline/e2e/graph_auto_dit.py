"""HunyuanImage-3 e2e (auto 拆分：diffusion 阶段，含 LLM prefill)

把原 auto 单图流程拆成两张图后的**第二段**：本图跑 LLM prefix_matching +
generate（recompute + prefill）后接 diffusion 生图。上游 LLM/CoT 阶段在
graph_auto_llm.py（``name="auto_llm"``）。entry 端两步派发
（_dispatch_auto_split）：先调 auto_llm 拿 output_tokens + ratio token，在 entry
解析 ratio→尺寸 + 提取 cot_text，再用重写后的 gen_image input_request 调本图，
**单独 ``-dit`` session id** 执行。

为什么本图要带 LLM 链路（而不是像 graph_generate.py 那样 parse→encode→
generate_image 直发）：DiT 的 prompt（多轮 history + 注入的 recaption CoT +
gen-image 占位 run）必须先经 LLM prefix_matching 在全局共享 KV 里复用已算前缀、
再由 generate 做 recompute+prefill 把本段 gen_image prompt 的 KV 写好，
diffusion.generate_image 复用这段刚 prefill 的前缀 KV。``-dit`` session 与
base/``-llm`` session 隔离——dit 的 prefill **不回写** LLM 多轮 history
（AR 阶段的 recaption KV ≠ diffusion 重 prefill 的 recaption KV，不可跨用）。

与旧的 auto 单图的区别：本图**不带** trigger_token_map / gen_rebuild_ctx /
_on_trigger_token 内联重建——cot_text 与尺寸已在 entry 解析好，parse_request
直接走 gen_image 分支产出 full_text_ids / full_text_uncond_ids；generate 端
``max_new_tokens=1``（entry 设）→ 只 prefill gen_image prompt，不做真 AR 文本解码，
yield ``step`` 给 diffusion 当前缀长度闸门。

整图：
    entry → llm.parse_request ──┬── (text 帧) ───────────────────────────┐
                                ├── (image 帧 i) ─┬─ vision.encode ─┐    │
                                │                 └─ vae.encode ─┐   │
                                └── ...                            ││    │
                                                                    ↓↓   ↓
                                       llm.get_embedding (text/full/uncond)
                                                            │
                                                            ↓
                                       llm.prefix_matching (写 -dit history_info)
                                                            │
                                                            ↓
                                       llm.generate (recompute + prefill, step)
                                                            │
                                                            ↓
                                       diffusion.generate_image (复用前缀 KV)
                                                            │
                                                            ↓
                                       vae.decode → image_b64

本图为**定义图**：声明全部 5 个 Role 与 2 个 GlobalParameters 的
``launch_order`` / ``needs_kv_pool_barrier`` / 名字，其余三张图
（graph_understand.py / graph_generate.py / graph_auto_llm.py）以
``RoleRef()`` / ``GlobalParametersRef()`` 按变量名跨图绑定到本图。多图通过多次
``--graph-config`` 一起加载，共用同一组 Role + GlobalParameters；同名 interface
跨图按 (role, interface) 去重路由到同一 backend handler。

launch_order
------------
- vae=0 / vision=0 / llm=1 / diffusion=1
- entry=2
"""
from omni_flow.control_flow.graph.graph_define import (
    BatchingStrategy,
    GlobalParameters,
    SessionLoadBalance,
    Placeholder,
    Role,
)


# ── Roles ────────────────────────────────────────────────────────────
# 本图为定义图：launch_order / needs_kv_pool_barrier 在此声明，其余图按变量名
# 跨图绑定（RoleRef）。
vae = Role(launch_order=0)
vision = Role(launch_order=0)
llm = Role(launch_order=1, needs_kv_pool_barrier=True)
diffusion = Role(launch_order=1, needs_kv_pool_barrier=True)
entry = Role(launch_order=2)


# 本图的 LLM 链路在 ``-dit`` session 下读写 history_info / kv_cache
# （复用前缀、隔离回写）。本图为定义图，其余图按变量名 GlobalParametersRef 绑定。
history_info = GlobalParameters()
kv_cache = GlobalParameters()


# ─────────────────────────────────────────────────────────────────────
# Step 1: parse_request — gen_image 模式，切分 messages 为 text/image 帧
# 按变量名绑定（框架按名匹配 yield 字段，非位置）：本图同时需要 LLM prefill
# 链路的字段（request_step / text_ids / hash_id / pad_token_id / max_new_tokens）
# 与 diffusion 的字段（full_text_ids / prompt_uncond_input_ids / vit_count /
# vae_count / diffusion_params）。``gen_rebuild_ctx`` 不绑——gen_image 模式
# 不产出它（cot-rewrite 已在 entry 做）。
# ─────────────────────────────────────────────────────────────────────
input_request = Placeholder()


(
    request_step, text_ids, hash_id, pad_token_id, vit_image, vae_image,
    max_new_tokens, sampling_params, diffusion_params, input_extra_infos,
    full_text_ids, prompt_uncond_input_ids, vit_count, vae_count,
) = (
    llm.parse_request(inputs_or=[[input_request]])
)
# ``prompt_uncond_input_ids``：CFG=2 时 SglangBackend gen_image tokenize 同时产出
# cond + uncond 两 row，preprocess 在第 0 帧把 uncond row 作为独立字段 yield
# （cfg=1 时不出现）。下游 get_embedding 单独 lookup 出 ``prompt_uncond_embs``
# 喂 diffusion，diffusion 端跟 cond 一起 cat 成 [cond, uncond] 做 batched CFG。
# ``full_text_ids``：frame 0 一次性 yield 整段 chat-template 渲染后的 prompt id
# （含 user prompt 前缀 + cot_text 注入的 assistant CoT + gen-image 占位 run +
# trailing），与 HF baseline ``output.tokens`` 形状对齐；下游 diffusion 整段消费。
# ``vit_count`` / ``vae_count``：cond image 数量标量，给 diffusion.generate_image
# 的 activate_by_count 当 image_embeds / vae_latents 阈值（t2i=0、ti2i=N）。


# ─────────────────────────────────────────────────────────────────────
# Step 2: cond image 双路编码 (per-frame；纯 t2i 时无 image 帧，两路 Role 都
# 不会激活)。parse_request 已把 cond image 拆成 vae 帧 + vit 帧，分别走
# vae.encode / vision.encode。vit/vae_spatial_shapes 供 prefix_matching
# 按 HF mRoPE 公式展开每 token 的 (t,h,w) 写进 history_input_positions。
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
# Step 3: get_embedding — 单 call site 同时跑三条路径（OR-groups）：
#   * OR-group 0 [text_ids]：per-frame text run lookup，yield ``text_emb``
#     给 prefix_matching。
#   * OR-group 1 [full_text_ids]：cond 整段，rename input_ids/full_text_emb，
#     给 diffusion。
#   * OR-group 2 [prompt_uncond_input_ids]：uncond 整段（cfg=2 才有），给 diffusion。
# 必须单 call site：同名 get_embedding 节点会塌缩成一个、互抢 parse_request 边，
# 使 text_emb 不产出、prefix_matching/generate 饿死（同图内同名 get_embedding
# 节点塌缩陷阱：第二次调用的输入组会覆盖第一次，丢失 text_ids→get_embedding 边）。
# ─────────────────────────────────────────────────────────────────────
full_text_emb, text_emb, prompt_uncond_embs = llm.embedding_lookup(
    inputs_or=[
        [text_ids],                # OR-group 0：per-frame，yield text_emb
        [full_text_ids],           # OR-group 1：cond 整段，yield full_text_emb
        [prompt_uncond_input_ids],    # OR-group 2：uncond 整段（cfg=2 才有），yield prompt_uncond_embs
    ],
    batching_strategy=BatchingStrategy.DynamicBatching,
    name_map_pairs=[
        "full_text_ids->input_ids:text_emb->full_text_emb",
        "prompt_uncond_input_ids->input_ids:text_emb->prompt_uncond_embs",
    ],
)


# ─────────────────────────────────────────────────────────────────────
# Step 4: prefix_matching — 在 ``-dit`` session 的 history_info 上匹配/写前缀。
# 4 OR-group（含 vae 帧），与 graph_auto_llm.py 的 prefix_matching 一致。
# ─────────────────────────────────────────────────────────────────────
prefix_len, recompute_len, extend_len, only_prefill, need_decode = llm.prefix_matching(
    inputs_or=[
        [request_step],
        [text_ids, text_emb, max_new_tokens],
        # vit 帧：vision.encode 出的 image_embeds + vit_spatial_shapes
        [hash_id, pad_token_id, image_embeds, vit_spatial_shapes, max_new_tokens],
        # vae 帧：vae.encode 出的 vae_latents（已 patch_embed 到 hidden）
        # + vae_spatial_shapes (per-image (token_h, token_w))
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
# Step 5: llm.generate — **只做 recompute + prefill，不 decode**（与 HF
# baseline 对齐：gen_image prompt 只走一次 prefill 把 KV 写进 static cache，
# 之后所有 denoise step 复用该前缀 KV，绝不在 gen_image prompt 上做 AR 采样）。
# entry 对 auto_dit 设 ``max_new_tokens=0`` → prefix_matching 末帧带
# ``only_prefill`` 而非 ``need_decode`` → generate 走纯 prefill 分支。
#
# OR-group：
#   * [prefix_len, recompute_len]：历史前缀未命中段重建（recompute 中间帧，
#     不 yield step/finish）。
#   * [prefix_len, extend_len, only_prefill]：本段 gen_image prompt 的 prefill
#     聚合帧。后端在 only_prefill 帧 prefill 写完 KV 后 yield 一帧
#     ``{step=prefill_len, finish=True}``（不流假 token），作为
#     diffusion.generate_image 的前缀长度断言闸门（step = 复用的前缀 token 数）。
# decode 组（need_decode/max_new_tokens/sampling_params）**不要**——dit 无真 AR。
# ─────────────────────────────────────────────────────────────────────
output_text, output_tokens, step, prefill_prefix_len, prefill_max_new_tokens = llm.generate(
    inputs_or=[
        [prefix_len, recompute_len, input_extra_infos],
        [prefix_len, extend_len, only_prefill, sampling_params, input_extra_infos],
        [prefix_len, extend_len, need_decode, max_new_tokens, sampling_params, input_extra_infos],
    ],
    global_parameters=[history_info, kv_cache],
    load_balance=SessionLoadBalance(),
    output_name_map={
        "prefix_len": "prefill_prefix_len",
        "max_new_tokens": "prefill_max_new_tokens",
    },
    config={
        "as_llm_prefill": True,
    },
)


# ─────────────────────────────────────────────────────────────────────
# Step 6: 生图 — diffusion 复用 Step 5 刚 prefill 的 ``-dit`` 前缀 KV。
# OR-group 0 用 [step]（generate 的 only_prefill 帧 yield 的前缀长度闸门）。
# **不**用 [finish, step]：generate 的 only_prefill 帧绝不 yield finish=True
# （否则 finish_flags 通道触发 entry graph_call 提前 break、diffusion 被 cancel——
# 与 graph_auto.py trigger 命中分支同理，gen_image 直发段没有真 AR finish）。
# ─────────────────────────────────────────────────────────────────────
latent_handle, latents_summary, latents = diffusion.generate_image(
    inputs_or=[
        # generate 的 prefill ``step``——前缀长度断言闸门（替代 auto 图的
        # [to_diffusion, step]：本图直发 gen_image，无 ratio trigger）。
        [prefill_prefix_len, prefill_max_new_tokens],
        # cond 整段 prompt（按 entry 解析 ratio 尺寸重建）。
        [full_text_ids, full_text_emb],
        # CFG=2 uncond 整段（cfg=1 时缺席，activate_by_count 给 0 不阻塞）。
        [prompt_uncond_input_ids, prompt_uncond_embs],
        # 含 cond image (ti2i 编辑路径)：framework per-frame fan-out 把
        # image_embeds / vae_latents 累成 List[Tensor]（一图一元素），
        # diffusion 端按 list 逐图 splice。
        [image_embeds],
        [vae_latents],
        # ``diffusion_params`` 与 ``vit_count`` / ``vae_count`` 同在
        # parse_request 第 0 帧产出（_frame0_extra_fields），同帧到达。
        # 动态 count 字段（image_embeds/vae_latents 的 activate_by_count 阈值）
        # **必须**作为桶的 slot 出现在 inputs_or 里，controller 才会在该字段
        # 到达时解析阈值（见 graph_parser.py:1813 契约 + bucket.py
        # slot_dynamic_count）。t2i 时 image_embeds/vae_latents 数据字段根本
        # 不产出，若把 count 挂在 [image_embeds, vit_count] 这种组里，组永不
        # 激活、count 也永不送达 → image_embeds slot 的动态阈值（0）永不解析
        # → 该 slot 恒"不满足" → can_fire 永远 False → generate_image 不激活
        # （t2t 现象：CoT 出文但直接退出、不生图）。故把 count 字段挂到
        # **必定产出**的 diffusion_params 组,保证 t2i/ti2i 都能送达解析。
        [diffusion_params],
        [vit_count, vae_count],
    ],
    # activate_by_count: 数量阈值闸门。step 是本图的"前缀已 prefill"信号，
    # generate 每轮 yield 一个；image_embeds / vae_latents 由 vit_count /
    # vae_count 决定（t2i=0 跳过、ti2i=N 等齐）。uncond 两字段阈值 0 =
    # cfg=1 时缺席也不卡门。其余整段 prompt / sampling / extras 各 1 个。
    activate_by_count={
        "prefill_prefix_len":      1,
        "prefill_max_new_tokens":  1,
        "full_text_ids":           1,
        "full_text_emb":           1,
        "prompt_uncond_input_ids":    1,
        "prompt_uncond_embs":    1,
        "diffusion_params":        1,
        "image_embeds":            vit_count,
        "vae_latents":             vae_count,
    },
    load_balance=SessionLoadBalance(),
    global_parameters=[history_info, kv_cache],
    input_name_map={
        "full_text_ids": "prompt_input_ids",
        "full_text_emb": "prompt_embs",
        "prefill_prefix_len": "prefix_len",
    },
)


image_b64 = vae.decode(
    inputs=[latent_handle, latents],
)


# ─────────────────────────────────────────────────────────────────────
# graph_call 入口
# ─────────────────────────────────────────────────────────────────────
entry._graph_call(
    name="auto_dit",
    inputs=[input_request],
    wait_outputs=[image_b64, latents_summary],
)


# 不显式定义 graph：parser 会自动扫描模块顶层的 RoleRef / GlobalParametersRef 组装。
