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
# run 帧里携带控制字段 max_new_tokens/sampling_params/input_extra_infos；
# merge_input 仅消费 history_info + request_step/text 输入并汇总 prefill_len。
request_step, text_ids, only_prefill, max_new_tokens, sampling_params, input_extra_infos = llm.parse_request(
    inputs_or=[
        [input_request],
    ],
)

text_emb = llm.get_embedding(
    inputs=[text_ids],
)

# 新契约：merge_input 的 global_parameters 仅 history_info，输出单字段 prefill_len。
# generate 在执行时基于 prefill_len + 控制字段自行解析 prefix/extend/recompute。
prefill_len = llm.merge_input(
    inputs_or=[
        [request_step],
        [text_ids, text_emb],
    ],
    global_parameters=[history_info],
    load_balance=SessionLoadBalance(),
)

output_text, output_tokens, audio_tokens, step = llm.generate( #finish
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
    wait_outputs=[output_text, output_tokens, audio_tokens, step],
    # finish_flags_or=[
    #     [finish, step],
    # ],
)
