"""
多间接路径菱形端到端测试图

结构：
    entry.preprocess  ──────────────────────────► llm.merge_input ──► llm.generate
        │                                              ▲
        ├──► llm.branch_a ───(ctrl_a + emb_a)─────────┤
        └──► llm.branch_b ───(ctrl_b + emb_b)─────────┘

从 entry.preprocess 到 llm.merge_input 共存在 **三条路径**：
  1) 直连：entry.preprocess → llm.merge_input（通过 round_id / hash_id）
  2) 间接 via A：entry.preprocess → llm.branch_a → llm.merge_input
  3) 间接 via B：entry.preprocess → llm.branch_b → llm.merge_input

其中 2 与 3 构成 **两条独立间接路径**（pre-sink 分别为 branch_a 与 branch_b），
这是验证「多间接路径菱形 race」bug 与 ECC 计数修复的最小端到端图。

若修复缺失：branch_a 的 ctrl 到达时，merge_input 侧 wait_path⊆active_path 成立
（wait={direct, via_a}, active 已含二者），会在 branch_b 数据到达前过早触发，
导致 merge_input 的 input_parameters 缺失 emb_b 字段。
若修复到位：expected_ctrl_count=2，必须 branch_a 与 branch_b 的 ctrl 都到齐
才会激活 merge_input，emb_a / emb_b 均完整。
"""
from omni_flow.control_flow.graph.graph_define import (
    Role, Graph,
    Placeholder,
    GlobalParameters,
    SessionLoadBalance,
)

history_info = GlobalParameters(name="history_info")

llm = Role(launch_order=0)
entry = Role(launch_order=1)

text = Placeholder()
round_id = Placeholder()
hash_id = Placeholder()
max_new_tokens = Placeholder()

# entry.preprocess 输出：一份给 branch_a，一份给 branch_b，其余直连 merge_input
to_a, to_b, direct_rid = entry.preprocess(
    inputs=[text, round_id, hash_id],
    global_parameters=[history_info],
)

# 两条独立间接分支：各自从 preprocess 出发，回到 merge_input
emb_a = llm.branch_a(
    inputs=[to_a],
    global_parameters=[history_info],
)
emb_b = llm.branch_b(
    inputs=[to_b],
    global_parameters=[history_info],
)

# 汇聚点：同一 OR group 同时等 direct（preprocess 直连）+ emb_a（via A）+ emb_b（via B）
extend_len = llm.merge_input(
    inputs_or=[
        [direct_rid, emb_a, emb_b],
    ],
    global_parameters=[history_info],
    load_balance=SessionLoadBalance(),
)

# 下游让 merge_input 真正被触发后能把结果送出去
output_text, output_tokens, decode_finish, step = llm.generate(
    inputs_or=[[extend_len, max_new_tokens]],
    global_parameters=[history_info],
    load_balance=SessionLoadBalance(),
)

entry._graph_call(
    name="send_request",
    inputs=[text, round_id, hash_id, max_new_tokens],
    wait_outputs=[output_text, output_tokens, step],
    finish_flags_or=[
        [decode_finish, step],
    ],
)


graph = Graph(
    roles=[entry, llm],
    global_parameters=[history_info],
)
