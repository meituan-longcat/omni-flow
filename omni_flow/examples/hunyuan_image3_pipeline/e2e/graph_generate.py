"""HunyuanImage-3 e2e (entry 直发生图分支)

Pure t2i / ti2i 直发路径——不进 LLM AR、不写 history。entry 端把整段
对话固定为 ``bot_task=image_generate`` 后丢进 ``input_request``，由本图
直接走 parse_request → (可选 cond image 编码) → diffusion.generate_image
→ vae.decode 返回图。

整图：
    entry → llm.parse_request ──┬── (text 帧) ──────────────────┐
                                │                                │
                                ├── (image 帧 i) ─┬─ vision.encode ─┐
                                │                 └─ vae.encode ─┐
                                └── ...                            ││
                                                                    ↓↓
                                       llm.get_embedding (合并 image_embeds 到 <img>)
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


# 与 graph_auto.py 共享同一份 GlobalParameters。本图不读写 history_info /
# kv_cache，按需 Ref 即可。
history_info = GlobalParametersRef()
kv_cache = GlobalParametersRef()


# ─────────────────────────────────────────────────────────────────────
# Step 1: parse_request — 切分 messages 为 text/image 帧
# ─────────────────────────────────────────────────────────────────────
input_request = Placeholder()


(
    request_step, text_ids, hash_id, pad_token_id, vit_image, vae_image,
    sampling_params, diffusion_params, full_text_ids, full_text_uncond_ids,
) = ( #max_new_tokens,  vit_count, vae_count
    llm.parse_request(inputs_or=[[input_request]])
)
# ``full_text_uncond_ids``：CFG=2 时 SglangBackend gen_image tokenize
# 同时产出 cond + uncond 两 row，preprocess 在第 0 帧把 uncond row 作为
# 独立字段 yield（cfg=1 时不出现）。下游 llm.get_embedding 单独 lookup
# 出 ``full_text_uncond_emb`` 喂给 diffusion，diffusion 端跟 cond 一起
# cat 成 [cond, uncond] list-of-rows 做 batched CFG forward。
# ``vit_count`` / ``vae_count``：parse_request 在帧 1 yield 出来的 cond image
# 数量标量（t2i 时 0、ti2i 时按 cond_vit_image / cond_vae_image run 数量）。
# 给 diffusion.generate_image 当 activate_by_count 阈值，让 t2i / ti2i 走同
# 一份 inputs_or（OR-AND 分支）+ 同一份 activate_by_count（数量阈值闸门）。
# ``full_text_ids``：preprocess.parse_request 在 frame 0 一次性 yield 出
# 整段 chat-template 渲染后的 prompt id 序列（包括 user prompt 前缀 +
# gen-image 占位 run + trailing），与 HF baseline ``output.tokens``
# 形状对齐——单条完整 token 序列，不分 run。下游 diffusion 整段消费。
# 其他 role（llm.get_embedding / vision.encode 等）不订阅这个字段，
# 自然不感知。


# ─────────────────────────────────────────────────────────────────────
# Step 2: cond image 双路编码（per-frame；纯 t2i 时无 image 帧，两路
# Role 都不会激活）。parse_request 已经把 cond image 拆成 vae 帧 + vit
# 帧（HunyuanImage-3 cond_joint_image 的 chat-template 顺序），分别走
# vae.encode / vision.encode。
# ─────────────────────────────────────────────────────────────────────
image_embeds = vision.encode( #, vit_spatial_shapes
    inputs_or=[[vit_image]],
    input_name_map={"vit_image": "image"},
)


vae_latents = vae.encode( #, vae_spatial_shapes
    inputs_or=[[vae_image]],
    input_name_map={"vae_image": "image"},
)


# ─────────────────────────────────────────────────────────────────────
# Step 3: get_embedding — 整段 prompt lookup（无 prefix_matching / generate，
#   故不需要 per-frame text_emb）。
#   * OR-group 0 [full_text_ids]：整段 prompt lookup，``name_map_pairs``
#     把 ``full_text_ids`` rename 为 forward 期望的 ``input_ids``，再把
#     yield 的 ``text_emb`` rename 为 ``full_text_emb`` 发给 diffusion。
#   * OR-group 1 [full_text_uncond_ids]：uncond 整段（cfg=2 才有）。
#   旧版本还有一条 [text_ids] per-frame OR-group（yield 未重命名的 ``text_emb``），
#   是给 graph_auto.py 的 prefix_matching / generate 用的。本图（entry 直发生图）
#   没有那两个节点，per-frame ``text_emb`` 无人消费——parse_request 仍流式出
#   text 帧，框架把这条孤儿路径懒处理、拖到 diffusion 之后才落地（纯浪费算力）。
#   故此处删掉 [text_ids] OR-group；text_ids 无消费方、自然丢弃。
# ─────────────────────────────────────────────────────────────────────
full_text_emb, full_text_uncond_emb = llm.embedding_lookup(
    inputs_or=[
        [full_text_ids],           # OR-group 0：cond 整段，yield full_text_emb
        [full_text_uncond_ids],    # OR-group 1：uncond 整段（cfg=2 才有），yield full_text_uncond_emb
    ],
    batching_stragegy=BatchingStrategy.DynamicBatching,
    name_map_pairs=[
        "full_text_ids->input_ids:text_emb->full_text_emb",
        "full_text_uncond_ids->input_ids:text_emb->full_text_uncond_emb",
    ],
)


# ─────────────────────────────────────────────────────────────────────
# Step 4: 生图
# ─────────────────────────────────────────────────────────────────────
latent_handle, latents_summary, latents = diffusion.generate_image(
    inputs_or=[
        # OR-group 0 (纯 t2i)：cond 整段 + sampling/extras。cfg=1 时 uncond
        # 字段缺席，不阻塞（activate_by_count 给 0）；cfg=2 时下面的
        # uncond OR-group 各贡献 1 个字段，dep manager 凑齐才激活。
        [full_text_ids, full_text_emb],
        [full_text_uncond_ids, full_text_uncond_emb],   # cfg=2 only
        # OR-group 1 (ti2i)：cond image。framework per-frame fan-out 把
        # image_embeds / vae_latents 累成 List[Tensor]（一图一元素），
        # diffusion 端按 list 逐图 splice，不需要 token_lengths 字段。
        [image_embeds],
        [vae_latents],
        [diffusion_params],
    ],
    # activate_by_count: 数量阈值闸门——dep ready 后再做一次"按数量凑齐"判定。
    # vit_count / vae_count 由 parse_request 计算（t2i=0、ti2i=N），自动注入到
    # inputs_or 让 dep manager 等齐；gate 拿它们的运行期值当 image_embeds /
    # vae_latents 的阈值（=0 则该字段本轮跳过、不阻塞）。其他 4 个数据字段是
    # 整段 prompt / sampling / extras，每轮各 1 个。
    # uncond 两字段阈值 0 = cfg=1 时它们不出现也不卡门；cfg=2 时
    # parse_request 推给 graph 的字段会让 dep manager 等齐——`activate_by_count`
    # 给 0 让 cfg=1 不阻塞；如果该字段被推就立刻消费。
    activate_by_count={
        "full_text_ids":            1,
        "full_text_emb":            1,
        # uncond 两字段阈值 0：cfg=1 时 preprocess 不发它们，dep manager
        # 不卡门；cfg=2 时它们到了 graph 自动消费。这样同一张图同时支持
        # cfg=1 / cfg=2 两条路径。
        "full_text_uncond_ids":     1,
        "full_text_uncond_emb":     1,
        "diffusion_params":         1,
        "image_embeds":             0,
        "vae_latents":              0,
    },
    load_balance=SessionLoadBalance(),
    global_parameters=[history_info, kv_cache],
    input_name_map={
        "full_text_ids": "input_ids",
        "full_text_emb": "text_emb",
        # uncond 流以原名透传给 diffusion（generate_image 的 stage 端
        # 会按 cfg_factor 决定是否拼接）。
    },
)


image_b64 = vae.decode(
    inputs=[latent_handle, latents],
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
