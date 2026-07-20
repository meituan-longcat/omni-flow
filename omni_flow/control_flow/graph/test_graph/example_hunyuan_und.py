"""HunyuanImage3 理解任务（图+文 → 文）的 Graph。

拓扑（modality fanout，参考 longcat_omni/graph.py）::

    entry.send_request(input_request)
        │
        ▼
    llm.preprocess(input_request)         # 按 modality 切 run，每帧一次 yield
        ├── text frame:  {text_ids, prefix_len, max_new_tokens, ...}
        │                 （text_ids 自身充当 KV 前缀匹配 key，不需 hash_id）
        └── image frame: {image, hash_id, pad_token_id, prefix_len, ...}
        │
        ├──[text frame: text_ids]──▶ llm.get_embedding(inputs=[text_ids])
        │                              └─▶ {input_ids, text_emb}
        │
        └──[image frame: image]────▶ vision.encode(inputs=[image])
                                       └─▶ {image_emb, vit_spatial_shapes}
                                           （output_name_map: image_embeds→image_emb）

    merge_input(inputs_or=[
        [input_ids, text_emb, prefix_len],                   # text 帧汇聚
        [hash_id, pad_token_id, image_emb, prefix_len],      # image 帧汇聚
    ])
        │ extend_len
        ▼
    llm.generate(inputs_or=[
        [prefix_len, recompute_len],                                    # recompute 帧
        [hash_id, prefix_len, extend_len, max_new_tokens,
         sampling_params, input_extra_infos, vit_spatial_shapes],
    ])
        ▲
        │ vit_spatial_shapes（vision 直连，仅 image 帧路径有此字段）
    vision.encode
        │ output_text, output_tokens, step
        ▼
    entry._graph_call.send_request(wait_outputs=[output_text, output_tokens, step])

设计约束
--------
- **vision 输出严禁接入 get_embedding**：image_emb 只走 merge_input，
  与 text_emb 在 merge_input 处按 prefix_len 各自写入 history_info 不同段。
- vit_spatial_shapes 由 vision 直连 generate（image 帧路径独有的 metadata
  通道，不参与 emb 合并）。曾经尝试改成 merge_input 透传，但 generate 主帧
  OR-group 把它列为依赖会导致 text 帧路径永远凑不齐字段，故回滚到直连。
- entry 端继续负责 hunyuan chat 模板拼接（拼 1024 个 <img> placeholder），
  preprocess 看到 prompt_ids 里的 <img> token 自动切成 image-run。
"""

from omni_flow.control_flow.graph.graph_define import (
    Graph,
    GlobalParameters,
    SessionLoadBalance,
    Placeholder,
    Role,
)

history_info = GlobalParameters(name="history_info")
kv_cache = GlobalParameters(name="kv_cache")

# launch_order：底层后端（llm / vision）先启动，entry 最后开放对外服务
llm = Role(launch_order=0)
vision = Role(launch_order=0)
entry = Role(launch_order=1)

input_request = Placeholder()

# ── preprocess：唯一请求入口，按 modality 切 run ────────────────────────────
# preprocess 根据 prompt_ids 中是否含 image_token_id 切成 text-run / image-run，
# 每个 run 单独 yield 一帧。framework 按帧的字段集自动 fanout 到下游：
#   - 含 text_ids 的帧  → llm.get_embedding
#   - 含 image     的帧  → vision.encode
#   - merge_input 的两个 or-group 分别等齐 text 帧 / image 帧再启动
request_step, text_ids, hash_id, pad_token_id, image, \
    max_new_tokens, sampling_params, input_extra_infos = llm.preprocess(
    inputs_or=[[input_request]],
)

# ── text 路径：text_ids → get_embedding（与 vision 完全解耦） ───────────────
input_ids, text_emb = llm.get_embedding(inputs=[text_ids])

# ── image 路径：image → vision → merge_input（与 get_embedding 完全解耦） ──
# vision_role 内部 yield 字段名 image_embeds，用 output_name_map 改成
# merge_input 已支持的 image_emb（preprocess.py:829）。vit_spatial_shapes
# 直连 generate（image 帧 metadata 旁路，不进 merge）。
image_emb, vit_spatial_shapes = vision.encode(
    inputs=[image],
    output_name_map={"image_embeds": "image_emb"},
)

# ── merge_input：两个 OR-group，text 帧 / image 帧分别汇聚 ─────────────────
# preprocess._write_one_page 按"哪个字段在场"判断 frame modality：
#   - text 帧（``text_ids`` 在场）：input_ids + text_emb，hash_ids 直接复用
#     input_ids 自身（同 prompt 同 page，无需额外 hash_id 通道）
#   - image 帧（``pad_token_id`` 在场）：pad_token_id + image_emb + hash_id，
#     写 history 时按 emb.shape[0] 把 pad_token_id broadcast 成 input_ids 段，
#     hash_ids 用 (round_hash ^ pos*magic) 散列避免 page_id 撞车
prefix_len, recompute_len, extend_len = llm.prefix_matching(
    inputs_or=[
        [request_step],
        [input_ids, text_emb],
        [hash_id, pad_token_id, image_emb],
    ],
    global_parameters=[history_info, kv_cache],
    load_balance=SessionLoadBalance(),
)

# ── generate：recompute 帧 + 主帧 ───────────────────────────────────────
# generate 在框架层面 yield 4 个字段（output_text / output_tokens /
# audio_tokens / step）；本例 server_output_keys 为空——audio_tokens 永远
# 不会有数据，故 wait_outputs 只取需要的 3 个。
# vit_spatial_shapes 来自 vision 直连，仅 image 帧路径携带；text 帧路径
# 不需要这个 metadata。
output_text, output_tokens, audio_tokens, step = llm.generate(
    inputs_or=[
        [prefix_len, recompute_len],
        [hash_id, prefix_len, extend_len, max_new_tokens, sampling_params, input_extra_infos, vit_spatial_shapes],
    ],
    global_parameters=[history_info, kv_cache],
    load_balance=SessionLoadBalance(),
)

entry._graph_call(
    name="send_request",
    inputs=[input_request],
    wait_outputs=[output_text, output_tokens, step],
)


graph = Graph(
    roles=[entry, vision, llm],
    global_parameters=[history_info, kv_cache],
)
