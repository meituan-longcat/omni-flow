"""HunyuanImage-3 e2e (auto 拆分：diffusion 阶段，含 LLM prefill)

把原 auto 单图流程拆成两张图后的**第二段**：本图重新解析最终的生图 prompt，
编码条件图后由 diffusion 做官方等价的首步完整行计算。上游 LLM/CoT 阶段在
graph_auto_llm.py（``name="auto_llm"``）。entry 端两步派发
（_dispatch_auto_split）：先调 auto_llm 拿 output_tokens，确认其中存在 ratio token
后把完整 token 序列交给本图；LLM preprocess 解析 ratio→尺寸并提取 cot_text，
**单独 ``-dit`` session id** 执行。

本图仍声明 ``join_input`` 链路，供多图图定义和接口契约检查复用；但 DiT 不复用
LLM prefill 产生的 KV。官方 HunyuanImage-3 在 denoise 首步用 ``mode=gen_image``
对完整条件行做一次 forward，在这个 forward 内注入 cond VAE/ViT/timestep 并生成
cache。普通 LLM prefill 的执行模式、位置编码和条件注入时机都不同，拿它的 KV
直接作为 DiT prefix 会导致 TI2I 退化成纹理/白图。Diffusion V2 因此消费
``full_text_ids`` 并从完整行重算；当前实现每个 denoise step 重算完整行，数值语义
与官方首步完整计算 + 后续静态 prefix cache 等价，仅性能更保守。

与旧的 auto 单图的区别：本图**不带** trigger_token_map / gen_rebuild_ctx /
_on_trigger_token 内联重建——cot_text 与尺寸已由本图 preprocess 解析，parse_request
直接走 gen_image 分支产出 prefix frames / dynamic_input_ids；generate 端
只 prefill gen_image prompt，不做真正的 AR 文本解码，yield ``step`` 给 diffusion
当前缀长度闸门。

整图：
    entry → llm.parse_request ──┬── (text 帧) ───────────────────────────┐
                                ├── (image 帧 i) ─┬─ vision.encode ─┐    │
                                │                 └─ vae_encoder.encode ─┐   │
                                └── ...                            ││    │
                                                                    ↓↓   ↓
                                       diffusion.generate_image (完整条件行重算)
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
vae_encoder = Role(launch_order=0)
vision = Role(launch_order=0)
llm = Role(launch_order=1, needs_kv_pool_barrier=True)
diffusion = Role(launch_order=1, needs_kv_pool_barrier=True)
entry = Role(launch_order=2)


# 本图的 LLM 链路在 ``-dit`` session 下读写 history_info / kv_cache
# （复用前缀、隔离回写）。understanding/CoT 能从请求 token 重建 KV；生图路径
# 也始终把完整 cond/uncond token 行交给 diffusion 做官方语义的完整重算，并不把
# LLM prefill KV 当作不可恢复的 handoff。因此完成请求的 provider 可以安全淘汰。
# 本图为定义图，其余图按变量名 GlobalParametersRef 绑定。
history_info = GlobalParameters()
kv_cache = GlobalParameters(recomputable=True)


# ─────────────────────────────────────────────────────────────────────
# Step 1: parse_request — gen_image 模式，切分 messages 为 text/image 帧
# 按变量名绑定（框架按名匹配 yield 字段，非位置）：本图同时需要 LLM prefill
# 链路的字段（request_step / text_ids / hash_id / pad_token_id / max_new_tokens）
# 与 diffusion 的字段（dynamic_input_ids / vit_count /
# vae_count / diffusion_params）。``gen_rebuild_ctx`` 不绑——gen_image 模式
# 不产出它（cot-rewrite 已在当前 preprocess 完成）。
# ─────────────────────────────────────────────────────────────────────
input_request = Placeholder()


(
    full_text_ids, modality_offset, modality_source_length, modality_count,
    request_step, hash_id, pad_token_id, vit_image, vae_image,
    joint_layout, max_new_tokens, sampling_params,
    diffusion_params, input_extra_infos, dynamic_input_ids,
    prompt_uncond_input_ids, vit_count, vae_count, uncond_count,
) = (
    llm.parse_request(inputs_or=[[input_request]], config={"join_mode": True})
)
# ``dynamic_input_ids``：CFG 各 row 的 [timestep/guidance?, image patches]；
# immutable prefix 由 join_input + generate 在 LLM 侧一次 prefill。
# ``vit_count`` / ``vae_count``：cond image 数量标量，给 diffusion.generate_image
# 的 activate_by_count 当 image_embeds / vae_latents 阈值（t2i=0、ti2i=N）。


# ─────────────────────────────────────────────────────────────────────
# Step 2: cond image 双路编码 (per-frame；纯 t2i 时无 image 帧，两路 Role 都
# 不会激活)。每张 cond image 是一个 joint frame，同时 fan-out 到 VAE / ViT；
# vit/vae_spatial_shapes 由 join_input 写入 compact block/grid metadata，
# forward 时据此重建当前 slice 的 mRoPE 与 attention mask。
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
# Step 3: join_input — 在 ``-dit`` session 的 history_info 上写入本段前缀。
# 文本和 separator 由 modeling 在非多模态 mask 位置做 native lookup。
# 与 graph_auto_llm.py 一致，把同一条件图的 VAE + separator + ViT 放进一个
# OR-group，由一次 join_input 连续写入并在同一次 prefill 使用 joint_full mask。
# ─────────────────────────────────────────────────────────────────────
(prefill_len, only_prefill, joined_max_new_tokens,
 joined_sampling_params, joined_input_extra_infos) = llm.join_input(
    inputs_or=[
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
# Step 5: llm.generate — 只做本段 gen_image prompt 的 prefill，不做真 AR decode。
# 统一用 [prefill_len, max_new_tokens, sampling_params, input_extra_infos]
# 驱动，避免依赖 prefix_len/recompute_len/extend_len/only_prefill/need_decode。
# 通过 output_name_map 输出 prefill_kv_len / prefill_max_new_tokens，
# 继续作为 diffusion.generate_image 的 KV 前缀长度闸门输入。
# ─────────────────────────────────────────────────────────────────────
output_text, output_tokens, step, prefill_kv_len, prefill_max_new_tokens = llm.generate(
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
    output_name_map={
        "kv_prefix_len": "prefill_kv_len",
        "max_new_tokens": "prefill_max_new_tokens",
    },
    config={
        "as_llm_prefill": True,
    },
)


# ─────────────────────────────────────────────────────────────────────
# Step 6: 生图 — 对齐官方首步 ``mode=gen_image`` 的完整条件行计算。
#
# 不向 diffusion 传 ``prefill_kv_len``：LLM prefill 的 KV 没有在官方 DiT 首步
# 语义下生成，不能作为条件 prefix 复用。``full_text_ids`` 包含 source VAE/ViT、
# 生成 timestep/patch placeholders 和 trailing tokens，modeling 在同一个 DiT
# forward 内完成 native lookup、条件图覆盖和 noisy-latent 覆盖。
# ─────────────────────────────────────────────────────────────────────
latent_handle, latents_summary, latents = diffusion.generate_image(
    inputs_or=[
        [full_text_ids],
        [prompt_uncond_input_ids],
        [image_embeds.attr(device="accelerator"), vit_spatial_shapes],
        [vae_latents.attr(device="accelerator"), vae_spatial_shapes],
        [diffusion_params],
        # Dynamic count fields must appear directly in the call so the static
        # graph planner can classify them as count dependencies.
        [vit_count, vae_count, uncond_count],
    ],
    activate_by_count={
        "full_text_ids": 1,
        "prompt_uncond_input_ids": uncond_count,
        "diffusion_params": 1,
        "image_embeds": vit_count,
        "vae_latents": vae_count,
    },
    input_name_map={
        "full_text_ids": "cond_input_ids",
    },
    load_balance=SessionLoadBalance(),
    global_parameters=[history_info, kv_cache],
)


image_b64 = vae.decode(
    inputs=[latent_handle, latents.attr(device="accelerator")],
    batching_strategy=BatchingStrategy.DynamicBatching,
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
