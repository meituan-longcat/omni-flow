"""探针图：pre-sink 单条边带【两个字段】进汇聚桶，验证 pre-sink 多 yield 时
前几帧只带其中一个字段、末帧才带齐两个字段的行为。

    entry.preprocess ──(direct_rid)──────────────► llm.merge_input
        └──► llm.branch_a ──(emb_a, aux_a)────────►┘

merge_input 的 input_0 是汇聚桶，slot-branch_a 声明 **两个字段** {emb_a, aux_a}
（同帧不变量：这条边的两个字段必须由 branch_a 同一次 yield 带齐才算 slot 满足）。
让 branch_a multi-yield：前 K-1 帧只 yield emb_a（缺 aux_a → 不满足该 slot），
末帧 yield {emb_a, aux_a}（满足）。观察桶/SLB 行为。
"""
from omni_flow.control_flow.graph.graph_define import (
    Role, Graph, Placeholder, GlobalParameters, SessionLoadBalance,
)

history_info = GlobalParameters(name="history_info")
llm = Role(launch_order=0)
entry = Role(launch_order=1)

text = Placeholder()
max_new_tokens = Placeholder()

to_a, direct_rid = entry.preprocess(
    inputs=[text],
    global_parameters=[history_info],
)

# pre-sink：一条边带两个字段 {emb_a, aux_a}
emb_a, aux_a = llm.branch_a(
    inputs=[to_a],
    global_parameters=[history_info],
)

# 汇聚桶：direct_rid（直连）+ {emb_a, aux_a}（branch_a 同帧两字段）
extend_len = llm.merge_input(
    inputs_or=[
        [direct_rid, emb_a, aux_a],
    ],
    global_parameters=[history_info],
    load_balance=SessionLoadBalance(),
)

output_text, output_tokens, decode_finish, step = llm.generate(
    inputs_or=[[extend_len, max_new_tokens]],
    global_parameters=[history_info],
    load_balance=SessionLoadBalance(),
)

entry._graph_call(
    name="send_request",
    inputs=[text, max_new_tokens],
    wait_outputs=[output_text, output_tokens, step],
)

graph = Graph(roles=[entry, llm], global_parameters=[history_info])
