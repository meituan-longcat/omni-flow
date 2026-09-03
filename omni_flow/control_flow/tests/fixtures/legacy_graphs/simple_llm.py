from omni_flow.control_flow.graph.graph_define import (
    Role, Graph,
    Placeholder,
    GlobalParameters,
    BatchingStrategy,
    SessionLoadBalance,
)

history_info = GlobalParameters(name="history_info")
kv_cache = GlobalParameters(name="kv_cache")

llm = Role(launch_order=0)    # 第一阶段：先启动，无需等待其他角色
entry = Role(launch_order=1)  # 第二阶段：等 llm 就绪后再对外服务

text = Placeholder()
round_id = Placeholder()
hash_id = Placeholder()
prefix_len = Placeholder()
max_new_tokens = Placeholder()

input_ids, text_emb = llm.get_embedding(
    inputs=[text],
    global_parameters=[history_info],
)
extend_len, new_paged_hash_ids = llm.merge_input(
    inputs_or=[
        [input_ids, text_emb, round_id, hash_id, prefix_len, max_new_tokens],
    ],
    global_parameters=[history_info, kv_cache],
    load_balance=SessionLoadBalance(),
)

output_text, output_tokens, audio_tokens, decode_finish, step = llm.generate(
    inputs_or=[[prefix_len, extend_len, max_new_tokens, new_paged_hash_ids]],
    global_parameters=[history_info, kv_cache], # , kv_cache
    load_balance=SessionLoadBalance(),
)
entry._graph_call(
    name="send_request",
    inputs=[text, round_id, hash_id, prefix_len, max_new_tokens],
    wait_outputs=[output_text, output_tokens, audio_tokens, step],
    finish_flags_or=[
        [decode_finish, step],
    ],
)


graph = Graph(
    roles=[
        entry,
        llm,
    ],
    global_parameters=[
        history_info,
        kv_cache,
    ],
)
