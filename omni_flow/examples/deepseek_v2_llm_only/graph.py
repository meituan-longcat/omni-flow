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

llm = Role(launch_order=0)    # 第一阶段：先启动，无需等待其他角色
entry = Role(launch_order=1)  # 第二阶段：等 llm 就绪后再对外服务

input_request = Placeholder()

# interrupt_generate 节点已删除：
# - 旧请求"打断 + flush + 写 session_ts" 由 cancel_generate / cancel_prefix_matching
#   钩子驱动（详见 sglang_backend.py 顶部 docstring）。
# - 新 GC 入口的 cancel_pre_call=True（默认）在 register 阶段会自动 cancel 同
#   session 前序 GC，框架按需调用对应钩子。

# parse_request 仅做请求解析，不读 history_info / 不做 KV cache 匹配。
# 对应 mixin 的 frame schema：
#   * 显式 step 帧（仅当请求 step != -1 / None 时 yield 一次）：{request_step}
#   * run 帧（互斥模态字段；prefix_matching 按字段在场识别模态）：
#       - text 帧：text_ids（KV key 由 text_ids 自身充当，不需 hash_id）
#       - 非文本帧：hash_id + pad_token_id + payload
#     共享：request_step=-1, sampling_params, input_extra_infos, max_new_tokens
# 每帧的绝对写入起点由 prefix_matching 内部从 base_offset 累加 extend 长度
# 推出，不需要 parse_request 带相对偏移。
# 本图为纯 LLM（仅 text 模态），所以只解构 text_ids，无 hash_id / pad_token_id。
request_step, text_ids, max_new_tokens, sampling_params, input_extra_infos = llm.parse_request(
    inputs_or=[
        [input_request],
    ],
)

text_emb = llm.embedding_lookup(
    inputs=[text_ids],
    batching_strategy=BatchingStrategy.DynamicBatching,
)

# prefix_matching 接管原 merge_input 的页写入 + 接管原 preprocess 的 prefix
# 匹配。先看 request_step（专门的 step 帧 / run 帧默认 -1）调 _match_by_step，
# 必要时 yield 一帧 {recompute_len, prefix_len, max_new_tokens=0} 给下游
# generate 走 recompute 分支；最后 yield 一帧汇总
# {prefix_len, recompute_len, extend_len}。每帧绝对写入起点由 prefix_matching
# 通过累加各帧 extend 长度推出，不需要 parse_request 显式标位。
# text 帧不需要 hash_id —— text_ids 自身就是 KV 前缀匹配 key。
prefix_len, recompute_len, extend_len, only_prefill, need_decode = llm.prefix_matching(
    inputs_or=[
        [request_step],
        [text_ids, text_emb, max_new_tokens],
    ],
    global_parameters=[history_info, kv_cache],
    load_balance=SessionLoadBalance(),
)

output_text, output_tokens, step = llm.generate( #finish
    inputs_or=[
        [prefix_len, recompute_len, input_extra_infos],
        [prefix_len, extend_len, only_prefill, sampling_params, input_extra_infos],
        [prefix_len, extend_len, need_decode, max_new_tokens, sampling_params, input_extra_infos],
    ],
    global_parameters=[history_info, kv_cache],
    load_balance=SessionLoadBalance(),
)

entry._graph_call(
    name="send_request",
    inputs=[input_request],
    wait_outputs=[output_text, output_tokens, step],
    # finish_flags_or=[
    #     [finish, step],
    # ],
)
