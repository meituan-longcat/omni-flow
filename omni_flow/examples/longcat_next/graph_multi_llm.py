"""LongcatNext Graph — 多 LLM 实例版（llm_text / llm_img / llm_aud 共享权重 + 共享 KV）。

拓扑::

    entry.send_request(input_request)
        │
        ▼
    entry.parse_request → vision_encoder.encode / audio_encoder.encode
        │                    （第 0 帧按 gen_image / gen_audio 三选一 yield
        │                     llm_text_gate / llm_img_gate / llm_aud_gate 作为下游 generate 的路由 gate）
        ▼
    llm_text.generate
        │
        ▼
    ┌─────────────┬─────────────┬─────────────┐
    │             │             │             │
    ▼             ▼             ▼             ▼
  llm_text     llm_img        llm_aud
  .generate    .generate      .generate
    │             │             │
    │ (gate:      │ (gate:      │ (gate:
    │  llm_text_  │  llm_img_   │  llm_aud_
    │  gate)      │  gate)      │  gate)
    │             │             │
    └─────────────┴──────┬──────┘
                         │ token 帧（按实例）:
                         │   llm_text → output_text / output_tokens / step
                         │   llm_img  → 同字段 + _i 后缀
                         │   llm_aud  → 同字段 + _a 后缀
                         │ finish 帧:
                         │   finish (framework 控制信号，不重命名)
                         │   mm_infos[_i,_a] / image_tokens[_i,_a] / audio_tokens[_i,_a]
                         │
    entry._graph_call（wait_outputs_or 直接消费三组流式 token 帧，

        │                       同请求只激活一组，entry 顺序取首个非空）
        │
        ├──▶ image_decoder.decode  ──── or-group [mm_infos, image_tokens]
        │                              (llm_img 路径通过 input_name_map 把
        │                               _i 后缀映射回原名)
        │
        └──▶ audio_decoder.decode  ──── or-group [mm_infos, audio_tokens]
                                       (llm_aud 路径 _a 后缀映射回原名)

路由 gate（llm_text_gate / llm_img_gate / llm_aud_gate）
-------------------------------------------------------
entry.parse_request 第 0 帧根据 input_extra_infos 三选一 yield 一个 gate
（命名与 Role 一一对应：llm_text → llm_text_gate，余同）：
  - 纯文本请求（!gen_image && !gen_audio）→ yield llm_text_gate
  - 生图请求（gen_image=True）              → yield llm_img_gate
  - 生音频请求（gen_audio=True）            → yield llm_aud_gate
未 yield 的 gate 字段在 framework 层让对应 generate 节点不激活，
天然把整条 generate 路由到唯一的 LLM 实例。

llm_text / llm_img / llm_aud 三者:
  - launch_order=1 同 4 卡 co-locate (TP=4)
  - OMNI_FLOW_SHARED_WEIGHT=1：权重 IPC 共享（owner 写、follower no-op）
  - enable_omni_kv_cache=True：KV cache 由原生 MM 管理
    走全局共享 PagedMemory IPC，三进程 _alloc_kv_cache 命中先到方的同一物理张量
  - needs_kv_pool_barrier=True：评估剩余显存前同步等所有成员完成权重加载，
    避免 KV pool 超分

字段命名策略（generate yield）
----------------------------
llm_text 保留 backend 原字段名（output_text / mm_infos / image_tokens / ...），让
单实例图 graph.py 与 entry.py 完全无感。llm_img / llm_aud 通过 output_name_map
加 _i / _a 后缀，避开同 module scope 三次相同变量名解包冲突。下游 decoder 用
input_name_map 把带后缀字段映射回原名，decoder forward 内部按原名取参数，零改动。

SglangBackendNext.generate 已有逻辑：finish 帧根据 input_extra_infos 的
gen_image / gen_audio 决定 image_tokens / audio_tokens 是全量 tensor 还是 None。

finish 机制
-----------
两个 decoder 各自 yield {"image_file": True} / {"audio_file": True}，
通过 finish_flags_or 的两个独立 or-group 告知 entry。两个 or-group 之间是 AND：
必须等 image_file 和 audio_file 都到达，会话才关闭。
"""

from omni_flow.control_flow.sdk.graph import KeyedLoadBalance, Role, Graph, Placeholder, GlobalParameters, BatchingStrategy, SessionLoadBalance

kv_cache = GlobalParameters()

vision_encoder = Role(launch_order=0)
audio_encoder = Role(launch_order=0)
image_decoder = Role(launch_order=0)
audio_decoder = Role(launch_order=0)
llm_text = Role(launch_order=1, needs_kv_pool_barrier=True)
llm_img = Role(launch_order=1, needs_kv_pool_barrier=True)
llm_aud = Role(launch_order=1, needs_kv_pool_barrier=True)

entry = Role(launch_order=2)

input_request = Placeholder()

# ── parse_request：按 modality 切 run，产出各帧字段 ──────────────────────────
# chat_template 解析 input_request，按 modality 拆成多帧逐帧 yield：
#   - text  帧：text_ids（本段 prompt token ids）
#   - image 帧：image（图像 payload）+ hash_id（图像内容 hash，供 KV 前缀匹配）
#   - audio 帧：audio（音频 payload）+ hash_id（音频内容 hash，供 KV 前缀匹配）
# 所有帧共享：request_step / max_new_tokens / sampling_params / input_extra_infos
#
# 路由 gate（仅第 0 帧，按 input_extra_infos 三选一 yield 唯一一个）：
#   - llm_text_gate : !gen_image && !gen_audio（纯文本）
#   - llm_img_gate  : gen_image=True
#   - llm_aud_gate  : gen_audio=True
# 未 yield 的 gate 不会送达对应 generate，该 generate 节点永不激活，
# 从而把整条 generate 路由到唯一 LLM 实例。
# join mode 额外产出模态在原 template 中的绝对 offset/source length。
(
    hash_id,
    pad_token_id,
    request_step,
    image,
    audio,
    modality_offset,
    modality_source_length,
    full_text_ids,
    modality_count,
    image_count,
    audio_count,
    max_new_tokens,
    sampling_params,
    input_extra_infos,
    llm_text_gate,
    llm_img_gate,
    llm_aud_gate,
) = entry.parse_request(
    inputs_or=[
        [input_request],
    ],
    config={
        "join_mode": True,
        "request_parser": {
            "implementation": "longcat_next.parse_request",
            "class": (
                "omni_flow.examples.longcat_next.role_impl."
                "sglang_backend_next_request.NextRequestParser"
            ),
            "source_role": "llm_text",
        },
    },
)

image_emb = vision_encoder.encode(
    load_balance=KeyedLoadBalance(input_key_name="hash_id"),
    inputs=[image, hash_id],
    batching_strategy=BatchingStrategy.DynamicBatching,
)

audio_emb = audio_encoder.encode(
    load_balance=KeyedLoadBalance(input_key_name="hash_id"),
    inputs=[audio, hash_id],
    batching_strategy=BatchingStrategy.DynamicBatching,
)


_GENERATE_OUTPUT_FIELDS = [
    "output_text",
    "output_tokens",
    "step",
    "mm_infos",
    "image_tokens",
    "audio_tokens",
    "replay_token",
]


def _suffix_map(suffix: str) -> dict:
    return {k: f"{k}_{suffix}" for k in _GENERATE_OUTPUT_FIELDS}


_generate_common_kwargs = dict(
    global_parameters=[kv_cache],
    load_balance=SessionLoadBalance(),
)

# 纯文本路径（保留原名，单实例图兼容）
output_text, output_tokens, step, replay_token = llm_text.generate(
    inputs_or=[
        [image_emb, modality_offset, modality_source_length, pad_token_id, hash_id],
        [audio_emb, modality_offset, modality_source_length, pad_token_id, hash_id],
        [
            full_text_ids,
            modality_count,
            image_count,
            audio_count,
            request_step,
            max_new_tokens,
            sampling_params,
            input_extra_infos,
            llm_text_gate,
        ],
    ],
    activate_by_count={
        "image_emb": image_count,
        "audio_emb": audio_count,
        "full_text_ids": 1,
    },
    load_balance=SessionLoadBalance(),
    passthrough_keys={"sampling_params": {}, "input_extra_infos": {}},
    global_parameters=[kv_cache],
    config={"assemble_input": True},
)

# 生图路径（_i 后缀）
output_text_i, output_tokens_i, step_i, mm_infos_i, image_tokens_i, replay_token_i = llm_img.generate(
    output_name_map=_suffix_map("i"),
    inputs_or=[
        [image_emb, modality_offset, modality_source_length, pad_token_id, hash_id],
        [audio_emb, modality_offset, modality_source_length, pad_token_id, hash_id],
        [
            full_text_ids,
            modality_count,
            image_count,
            audio_count,
            request_step,
            max_new_tokens,
            sampling_params,
            input_extra_infos,
            llm_img_gate,
        ],
    ],
    activate_by_count={
        "image_emb": image_count,
        "audio_emb": audio_count,
        "full_text_ids": 1,
    },
    load_balance=SessionLoadBalance(),
    passthrough_keys={"sampling_params": {}, "input_extra_infos": {}},
    global_parameters=[kv_cache],
    config={"assemble_input": True},
)

# 生音频路径（_a 后缀）
output_text_a, output_tokens_a, step_a, mm_infos_a, audio_tokens_a, replay_token_a = llm_aud.generate(
    output_name_map=_suffix_map("a"),
    inputs_or=[
        [image_emb, modality_offset, modality_source_length, pad_token_id, hash_id],
        [audio_emb, modality_offset, modality_source_length, pad_token_id, hash_id],
        [
            full_text_ids,
            modality_count,
            image_count,
            audio_count,
            request_step,
            max_new_tokens,
            sampling_params,
            input_extra_infos,
            llm_aud_gate,
        ],
    ],
    activate_by_count={
        "image_emb": image_count,
        "audio_emb": audio_count,
        "full_text_ids": 1,
    },
    load_balance=SessionLoadBalance(),
    passthrough_keys={"sampling_params": {}, "input_extra_infos": {}},
    global_parameters=[kv_cache],
    config={"assemble_input": True},
)


# llm_img 路径走 _i 后缀，通过 input_name_map 映射回 decoder 期待的原名
# （decoder forward 内部按 mm_infos / image_tokens 取参数，完全不动）。
image_file = image_decoder.decode(
    inputs_or=[
        [mm_infos_i, image_tokens_i],
    ],
    input_name_map={
        "mm_infos_i": "mm_infos",
        "image_tokens_i": "image_tokens",
    },
    batching_strategy=BatchingStrategy.DynamicBatching,
    load_balance=SessionLoadBalance(),
)

# llm_aud 路径 _a 后缀映射回原名。
audio_file = audio_decoder.decode(
    inputs_or=[
        [mm_infos_a, audio_tokens_a],
    ],
    input_name_map={
        "mm_infos_a": "mm_infos",
        "audio_tokens_a": "audio_tokens",
    },
    load_balance=SessionLoadBalance(),
)

# ── entry._graph_call ────────────────────────────────────────────────────────
# wait_outputs_or：三个独立 OR group，每组对应一个 generate 的 yield 字段。
#   关键：扁平 wait_outputs 会让三家 generate 全部进同一个 sink group（wait_0），
#   多生产者 sink group 走 join 桶语义，必须三家全到齐桶才 fire——但路由 gate 保证
#   只激活一家，桶永远不 fire，wait 帧 push 不出来（=> 客户端只收 finish）。
#   拆成 3 个独立 group 后，每组单生产者直连 sink，on_inbound 即时 push。
# finish_flags_or：两路 decoder 各自 yield 一帧 done 信号，分两个独立 or-group。
#   框架语义：每个 or-group 内部是 OR，or-group 之间是 AND——
#   必须等 image_file 和 audio_file 都到达，会话才关闭，
#   避免任意一路 decoder 未完成解码就过早退出。
entry._graph_call(
    name="send_request",
    inputs=[input_request],
    wait_outputs_or=[
        [output_text, output_tokens, step],
        [replay_token],
        [output_text_i, output_tokens_i, step_i],
        [replay_token_i],
        [output_text_a, output_tokens_a, step_a],
        [replay_token_a],
    ],
    finish_flags_or=[
        [image_file],
        [audio_file],
    ],
)
