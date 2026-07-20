from omni_flow.control_flow.graph.graph_define import (
    Role, Graph,
    Placeholder,
    GlobalParameters,
    BatchingStrategy,
    SessionLoadBalance,
)

history_info = GlobalParameters()
# history_paged_hash_ids = GlobalParameters(name="history_paged_hash_ids", get_with_key=["req.meta.session_id"])
# kv_cache = GlobalParameters(name="kv_cache", get_with_page_ids=["global_parameters.history_paged_hash_ids", "req.inputs.new_paged_hash_ids"])
kv_cache = GlobalParameters()

llm = Role(launch_order=0, needs_kv_pool_barrier=True)    # 第一阶段：先启动，无需等待其他角色
llm_prefill = Role(launch_order=0, needs_kv_pool_barrier=True)    # 第一阶段：先启动，无需等待其他角色
# needs_kv_pool_barrier=True 让 kv_barrier_planner.plan_kv_sync_expected 把 llm/llm_prefill
# 计入 OMNI_FLOW_KV_SYNC_EXPECTED_AUTO；缺失时先到方独自 finalize 会跳过 SHRINK，
# 两 role 的 KV slot/page 索引对不齐 → round 1 prefix reuse 拉回错乱 KV 导致输出退化
# ("The post.\n" 循环)。详见 .bugs/BUG_PD_MULTI_ROUND_KV_SYNC_EXPECTED_MISSING.md。
entry = Role(launch_order=1)  # 第二阶段：等 llm 就绪后再对外服务

input_request = Placeholder()

# interrupt_generate 节点已删除：
# - 旧请求"打断 + flush + 写 session_ts" 由 cancel_generate / cancel_prefix_matching
#   钩子驱动（详见 sglang_backend.py 顶部 docstring）。
# - 新 GC 入口的 cancel_pre_call=True（默认）在 register 阶段会自动 cancel 同
#   session 前序 GC，框架按需调用对应钩子。
request_step, text_ids, max_new_tokens, sampling_params, input_extra_infos = llm_prefill.parse_request(
    inputs_or=[
        [input_request],
    ],
)

input_ids, text_emb = llm_prefill.embedding_lookup(
    inputs=[text_ids],
    batching_strategy=BatchingStrategy.DynamicBatching,
)

# 与 graph.py 对齐：两个 OR-group。
# - [request_step] 仅在显式指定 step 时被 parse_request 单独 yield 一帧激活；
# - [text_ids, text_emb] 是常规 text 推理路径（text_ids 自身充当 KV 前缀匹配
#   key，不需要 hash_id —— 见 compute_flow/preprocess/preprocess.py 中 run frame
#   schema 注释）。
# 旧写法 [hash_id, input_ids, text_emb, request_step] 把跨 frame 字段放进同一个
# OR-group：parse_request 在 text 模态下既不 yield hash_id 也不在 run frame 里
# 带 request_step，导致 controller.py:1078 的 per-edge full_hit 永久失败，
# UNREACHABLE(empty) 透传后整个 GC 走 finish_empty 兜底。
prefix_len, recompute_len, extend_len, only_prefill, need_decode = llm_prefill.prefix_matching(
    inputs_or=[
        [request_step],
        [text_ids, text_emb, max_new_tokens],
    ],
    global_parameters=[history_info, kv_cache],
    load_balance=SessionLoadBalance(),
)

prefill_output_text, prefill_output_tokens, prefill_audio_tokens, prefill_step, prefill_prefix_len, prefill_extend_len, prefill_max_new_tokens = llm_prefill.generate(
    inputs_or=[
        [prefix_len, recompute_len, input_extra_infos],
        [prefix_len, extend_len, only_prefill, sampling_params, input_extra_infos],
        [prefix_len, extend_len, need_decode, max_new_tokens, sampling_params, input_extra_infos],
    ],
    global_parameters=[history_info, kv_cache],
    load_balance=SessionLoadBalance(),
    output_name_map={
        "output_text": "prefill_output_text",
        "output_tokens": "prefill_output_tokens",
        "audio_tokens": "prefill_audio_tokens",
        "step": "prefill_step",
        "prefix_len": "prefill_prefix_len",
        "extend_len": "prefill_extend_len",
        "max_new_tokens": "prefill_max_new_tokens",
    },
)

output_text, output_tokens, audio_tokens, step = llm.generate(
    inputs_or=[
        # 单 OR-group，混合两个上游字段：
        # - prefill_step / prefill_max_new_tokens 来自 llm_prefill.generate（结束帧
        #   同帧带齐两个字段 → 来自 prefill.generate 的那条边 full_hit 命中）；
        # - sampling_params / input_extra_infos 来自 llm_prefill.parse_request 的
        #   末帧（is_last & max_new_tokens>0 时同帧 yield → 来自 parse_request 的
        #   那条边 full_hit 命中）。
        # 框架对每条 ctrl_edge 独立做 src_fields ⊆ output_keys 的子集命中（见
        # controller.py:1057-1097），同一 slot 内的多条边各自 ARRIVED 后聚合才
        # 激活节点。拆成两个 OR-group 反而触发 OR 语义抢跑：parse_request 先到
        # 就单独激活 decode，导致 prefix_len/max_new_tokens 为 None。
        [prefill_prefix_len, prefill_extend_len, prefill_max_new_tokens, sampling_params, input_extra_infos],
    ],
    global_parameters=[history_info, kv_cache],
    load_balance=SessionLoadBalance(),
    input_name_map={
        "prefill_prefix_len": "prefix_len",
        "prefill_extend_len": "extend_len",
        "prefill_max_new_tokens": "max_new_tokens",
    },
)

entry._graph_call(
    name="send_request",
    inputs=[input_request],
    wait_outputs_or=[
        [output_text, output_tokens, audio_tokens, step],
        [prefill_output_text, prefill_output_tokens, prefill_audio_tokens, prefill_step],
    ],
    wait_output_name_map={
        "prefill_output_text": "output_text",
        "prefill_output_tokens": "output_tokens",
        "prefill_audio_tokens": "audio_tokens",
        "prefill_step": "step",
    },
    # finish_flags_or=[
    #     [decode_finish, step],
    #     [prefill_finish, prefill_step],
    # ],
    # finish_flag_name_map={
    #     "prefill_step": "step",
    # }
)

