# =============================================================================
# deepseek_v2_llm_only_legacy.py
# -----------------------------------------------------------------------------
# 在 cancel_generate / cancel_merge_input 钩子改造之前，
# omni_flow/examples/deepseek_v2_llm_only/graph.py 的旧版本快照。
# 含 interrupt_generate 节点（preprocess 的前驱依赖），用于：
#   - 验证依赖传播 / 控制信号 / 死锁等历史行为的 e2e 测试
#     （test_e2e_flow_real.py / test_concurrent_gc_deadlock.py 等）
# 当前生产路径已迁移到由框架的 cancel_pre_call 机制驱动；新代码不应再使用本图。
# =============================================================================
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

input_request = Placeholder()

interrupt_down = llm.interrupt_generate(
    inputs_or=[
        [input_request],
    ],
    global_parameters=[history_info, kv_cache],
    load_balance=SessionLoadBalance(),
)

round_id, text, prefix_len, recompute_len, max_new_tokens, sampling_params, input_extra_infos = llm.preprocess(
    inputs_or=[
        [input_request, interrupt_down],
    ],
    global_parameters=[history_info, kv_cache],
    load_balance=SessionLoadBalance(),
)

input_ids, text_emb = llm.get_embedding(
    inputs=[text],
)

extend_len = llm.merge_input(
    inputs_or=[
        [round_id, input_ids, text_emb, prefix_len],
    ],
    global_parameters=[history_info],
    load_balance=SessionLoadBalance(),
)

output_text, output_tokens, audio_tokens, step = llm.generate(  # finish
    inputs_or=[
        [prefix_len, recompute_len],
        [round_id, prefix_len, extend_len, max_new_tokens, sampling_params, input_extra_infos],
    ],
    global_parameters=[history_info, kv_cache],
    load_balance=SessionLoadBalance(),
)

entry._graph_call(
    name="send_request",
    inputs=[input_request],
    wait_outputs=[output_text, output_tokens, audio_tokens, step],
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
