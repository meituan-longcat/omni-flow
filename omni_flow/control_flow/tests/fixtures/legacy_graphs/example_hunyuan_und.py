"""HunyuanImage3 理解任务（图+文 → 文）的 Graph。

拓扑（modality fanout，参考 longcat_omni/graph.py）::

    entry.send_request(input_request)
        │
        ▼
    llm.parse_request(input_request)       # 按 modality 切 run，每帧一次 yield
        ├── text frame:  {text_ids, ...}
        └── image frame: {image, hash_id, pad_token_id, ...}
        │
        ├──[text frame: text_ids]──▶ llm.get_embedding(inputs=[text_ids])
        │                              └─▶ {input_ids, text_emb}
        │
        └──[image frame: image]────▶ vision.encode(inputs=[image])
                                       └─▶ {image_emb, vit_spatial_shapes}

    llm.merge_input(inputs_or=[
        [request_step],
        [input_ids, text_emb],
        [hash_id, pad_token_id, image_emb, vit_spatial_shapes],
    ])
        │ prefill_len
        ▼
    llm.generate(inputs=[
        prefill_len, max_new_tokens, sampling_params, input_extra_infos
    ])
        │ output_text, output_tokens, step
        ▼
    entry._graph_call.send_request(wait_outputs=[output_text, output_tokens, step])

设计约束
--------
- vision 输出严禁接入 get_embedding：image_emb 只走 merge_input，
  与 text_emb 在 merge_input 处按帧写入 history_info。
- merge_input 只负责 history 合并/回滚并输出 prefill_len，不访问 kv_cache；
  因此 merge_input 的 global_parameters 仅传 history_info。
- vit_spatial_shapes 作为 image 帧 metadata 与 image_emb 同组进入 merge_input，
  供多模态帧写 history 时恢复空间布局；generate 不再依赖该字段。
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

# ── parse_request：唯一请求入口，按 modality 切 run ─────────────────────────
# parse_request 根据 prompt_ids 中是否含 image_token_id 切成 text-run / image-run，
# 每个 run 单独 yield 一帧。framework 按帧字段自动 fanout 到下游：
#   - 含 text_ids 的帧  → llm.get_embedding
#   - 含 image     的帧  → vision.encode
#   - merge_input 的 OR-group 分别等齐 text 帧 / image 帧再启动
request_step, text_ids, hash_id, pad_token_id, image, \
    only_prefill, max_new_tokens, sampling_params, input_extra_infos = llm.parse_request(
    inputs_or=[[input_request]],
)

# ── text 路径：text_ids → get_embedding（与 vision 完全解耦） ───────────────
input_ids, text_emb = llm.get_embedding(inputs=[text_ids])

# ── image 路径：image → vision → merge_input（与 get_embedding 完全解耦） ──
# vision_role 内部 yield 字段名 image_embeds，用 output_name_map 改成
# merge_input 已支持的 image_emb。vit_spatial_shapes 与 image_emb 同组汇入
# merge_input，用于 image 帧的空间布局信息。
image_emb, vit_spatial_shapes = vision.encode(
    inputs=[image],
    output_name_map={"image_embeds": "image_emb"},
)

# ── merge_input：只做 history 合并/回滚，输出 prefill_len ─────────────────────
# merge_input 不访问 kv_cache，只依赖 history_info；其中 request_step 用于
# rollback/append 边界，text/image 两组分别写入各自帧段。
prefill_len = llm.merge_input(
    inputs_or=[
        [request_step],
        [input_ids, text_emb],
        [hash_id, pad_token_id, image_emb, vit_spatial_shapes],
    ],
    global_parameters=[history_info],
    load_balance=SessionLoadBalance(),
)

# ── generate：消费 prefill_len + parse_request 控制字段 ───────────────────────
# generate 在执行期基于 prefill_len 解析 prefix/extend，并结合
# max_new_tokens/sampling_params/input_extra_infos 完成解码。
output_text, output_tokens, audio_tokens, step = llm.generate(
    inputs_or=[
        [prefill_len, only_prefill, input_extra_infos],
        [prefill_len, max_new_tokens, sampling_params, input_extra_infos]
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
