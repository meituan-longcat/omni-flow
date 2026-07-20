"""LongcatNext Graph（多模输入拓扑，支持 vision + audio encoder/decoder）。

拓扑::

    entry.send_request(input_request)
        │
        ▼
    llm.parse_request → embedding_lookup / vision_encoder.encode / audio_encoder.encode
        │
        ▼
    llm.prefix_matching
        │
        ▼
    llm.generate
        │ token 帧: output_text / output_tokens / step
        │ finish 帧: finish / step / mm_infos / image_tokens / audio_tokens
        │   └── mm_infos + image_tokens + audio_tokens 附加到 finish 帧
        │
        ├──▶ entry._graph_call（wait_outputs 直接消费 generate 的流式 token 帧）
        │
        ├──▶ image_decoder.decode（单路 or-group，sink 节点）
        │       [mm_infos, image_tokens]
        │           → or-group 0：finish 帧携带 image_tokens，按需解码图像
        │
        └──▶ audio_decoder.decode（单路 or-group，sink 节点）
                [mm_infos, audio_tokens]
                    → or-group 0：finish 帧携带 audio_tokens，按需解码音频

mm_infos / image_tokens / audio_tokens 传递策略
-------------------------------------------
SglangBackendNext.generate 在请求开始时从 input_extra_infos 解析 mm_infos；
同时在内部逐帧累积 multi_tokens，finish 帧输出时将：
  - mm_infos（JSON str）附加到 finish 帧
  - image_tokens：gen_image=True 时为全量 tensor，否则为 None
  - audio_tokens：gen_audio=True 时为全量 tensor，否则为 None
两个 decoder 各取对应字段，互不干扰。

finish 机制
-----------
两个 decoder 各自 yield {"image_file": True} / {"audio_file": True}，
通过 finish_flags_or 的两个独立 or-group 告知 entry：
- 两个 or-group 内部是 OR（当前每组只有一个字段，实际退化为单路）。
- 两个 or-group 之间是 AND：必须等 image_file 和 audio_file
  都到达，会话才关闭（AND 语义保证两路 decoder 都完成后再退出）。
- 只有 gen_image / gen_audio 为 True，对应 decoder 的 finish 帧 forward
  才会 yield 一次 done 信号。

generate yield 字段约定（参考 config_sglang.yaml request_cache_config）：
- token 帧：output_text / output_tokens / step
  - multi_tokens：每步都产出（shape [1, 8]，longcat sampler 输出）
- finish 帧（最末一帧）：finish / step / mm_infos / image_tokens / audio_tokens
  - mm_infos：JSON str，含 gen_audio/gen_image/token_w（由 SglangBackendNext 附加）
  - image_tokens：gen_image=True 时为全量 tensor，否则为 None
  - audio_tokens：gen_audio=True 时为全量 tensor，否则为 None
"""

from omni_flow.control_flow.graph.graph_define import (
    Role, Graph,
    Placeholder,
    GlobalParameters,
    BatchingStrategy,
    SessionLoadBalance,
)

history_info = GlobalParameters()
kv_cache = GlobalParameters()

# launch_order：
#   0 - vision_encoder / audio_encoder / image_decoder / audio_decoder
#       （REAL mode 加载权重；必须在 llm 之前启动完毕，
#        避免 sglang init_torch_distributed 因 4 卡显存不平衡 abort）
#   1 - llm（TP=4，单实例，主推理链路）
#   2 - entry（HTTP 入口，等所有 role 就绪再开放服务）
vision_encoder = Role(launch_order=0)
audio_encoder = Role(launch_order=0)
image_decoder = Role(launch_order=0)
audio_decoder = Role(launch_order=0)
llm = Role(launch_order=1)

entry = Role(launch_order=2)

input_request = Placeholder()

# ── parse_request：按 modality 切 run，产出各帧字段 ──────────────────────────
# chat_template 解析 input_request，按 modality 拆成多帧逐帧 yield：
#   - text  帧：text_ids（本段 prompt token ids）
#   - image 帧：image（图像 payload）+ hash_id（图像内容 hash，供 KV 前缀匹配）
#   - audio 帧：audio（音频 payload）+ hash_id（音频内容 hash，供 KV 前缀匹配）
# 所有帧共享：request_step / max_new_tokens / sampling_params / input_extra_infos
# 帧不带绝对写入位置，prefix_matching 用 base_offset + 累加 frame_extend 推算。
hash_id, text_ids, pad_token_id, request_step, image, audio, \
    max_new_tokens, sampling_params, input_extra_infos = llm.parse_request(
    inputs_or=[
        [input_request],
    ],
)

# ── vision_encoder：image 帧 → image_emb ────────────────────────────────────
# encode 收 parse_request 产出的 image 字段（图像 payload），
# 返回视觉嵌入 image_emb（prefix_matching 用 emb.shape[0] 推算 extend_len）。
# 纯文本请求时 image 字段不在场，本路径不被触发。
image_emb = vision_encoder.encode(
    inputs=[image],
)

# ── audio_encoder：audio 帧 → audio_emb ────────────────────────────────────
# encode 收 parse_request 产出的 audio 字段（音频 payload），
# 返回音频嵌入 audio_emb（prefix_matching 用 emb.shape[0] 推算 extend_len）。
# 纯文本请求时 audio 字段不在场，本路径不被触发。
audio_emb = audio_encoder.encode(
    inputs=[audio],
)

# ── embedding_lookup：text_ids → text_emb ──────────────────────────────────────
text_emb = llm.embedding_lookup(
    inputs=[text_ids],
    batching_strategy=BatchingStrategy.DynamicBatching,
)

# ── prefix_matching：四路 OR-group，各帧独立触发 ─────────────────────────────
# 四条路对应四种帧类型，字段凑齐即触发：
#   step  帧：[request_step]                        → 触发 recompute 分支
#   text  帧：[text_ids, text_emb]                  → text_ids 自身充当 KV key
#   image 帧：[hash_id, pad_token_id, image_emb]    → pad_token_id 来自 parse_request
#   audio 帧：[hash_id, pad_token_id, audio_emb]    → pad_token_id 来自 parse_request
# 最终汇总 yield 一帧 {prefix_len, recompute_len, extend_len}。
prefix_len, recompute_len, extend_len, only_prefill, need_decode = llm.prefix_matching(
    inputs_or=[
        [request_step],
        [text_ids, text_emb, max_new_tokens],
        [hash_id, pad_token_id, image_emb, max_new_tokens],
        [hash_id, pad_token_id, audio_emb, max_new_tokens],
    ],
    global_parameters=[history_info, kv_cache],
    load_balance=SessionLoadBalance(),
)

# ── generate：recompute 帧 + 中间帧 + 主帧 ──────────────────────────────────
# yield 字段：
#   token 帧：output_text / output_tokens / step
#   finish 帧（最末一帧）：finish / step / mm_infos / image_tokens / audio_tokens
#     - mm_infos 由 SglangBackendNext.generate 附加到 finish 帧（JSON str）
#     - image_tokens：gen_image=True 时为全量 tensor，否则为 None
#     - audio_tokens：gen_audio=True 时为全量 tensor，否则为 None
#     两个 decoder 各取对应字段，互不干扰
#
# OR-group 语义：
#   [prefix_len, recompute_len]                                        → recompute 帧（写 KV、不产 token）
#   [prefix_len, extend_len, only_prefill]                             → 中间帧（多模态非末尾段，真 prefill 写 KV、不产 token）
#   [prefix_len, extend_len, need_decode, max_new_tokens, ...]         → 末尾主帧（真 generate，产 token 流）
# only_prefill / need_decode 由 SglangBackendNext.prefix_matching 按 is_last_run 注入。
output_text, output_tokens, step, mm_infos, image_tokens, audio_tokens = llm.generate(
    inputs_or=[
        [prefix_len, recompute_len, input_extra_infos],
        [prefix_len, extend_len, only_prefill, sampling_params, input_extra_infos],
        [prefix_len, extend_len, need_decode, max_new_tokens, sampling_params, input_extra_infos],
    ],
    global_parameters=[history_info, kv_cache],
    load_balance=SessionLoadBalance(),
)

# ── image_decoder.decode：单路 or-group ──────────────────────────────────
# or-group 0 [mm_infos, image_tokens]：
#   finish 帧携带 mm_infos 和 image_tokens（gen_image=True 时为全量 tensor，否则为 None）。
#   按需解码图像，yield done。image_tokens=None 时跳过解码。
# entry 通过 finish_flags_or 订阅 done 信号，每次请求只触发一次
image_file = image_decoder.decode(
    inputs_or=[
        [mm_infos, image_tokens],  # finish 帧：image_tokens 仅图像请求时有效
    ],
    load_balance=SessionLoadBalance(),
)

# ── audio_decoder.decode：单路 or-group（与 image_decoder 对称）──────────
# or-group 0 [mm_infos, audio_tokens]：
#   finish 帧携带 mm_infos 和 audio_tokens（gen_audio=True 时为全量 tensor，否则为 None）。
#   按需解码音频，yield done。audio_tokens=None 时跳过解码。
# entry 通过 finish_flags_or 订阅 done 信号，每次请求只触发一次
audio_file = audio_decoder.decode(
    inputs_or=[
        [mm_infos, audio_tokens],  # finish 帧：audio_tokens 仅音频请求时有效
    ],
    load_balance=SessionLoadBalance(),
)

# ── entry._graph_call ────────────────────────────────────────────────────────
# wait_outputs：流式 token 帧输出，直接来自 generate。
# finish_flags_or：两路 decoder 各自 yield 一帧 done 信号，分两个独立 or-group。
#   框架语义：两个 or-group 内部是 OR，两个 or-group 之间是 AND——
#   必须等 image_file 和 audio_file 都到达，会话才关闭，
#   避免任意一路 decoder 未完成解码就过早退出。
entry._graph_call(
    name="send_request",
    inputs=[input_request],
    wait_outputs=[output_text, output_tokens, step],
    finish_flags_or=[
        [image_file],
        [audio_file],
    ],
)
