r"""
空返回间接分支 + 深层下游链（回归屏障）

结构：
    entry.preprocess = A
         │  │
         │  └────► llm.branch_b = B ──(emb_b)──┐
         │                                     │
         └──────────── direct_rid ────────────►│
                                               ▼
                                     llm.merge_input = D
                                               │
                                               ▼
                                        llm.stage_e = E
                                               │
                                               ▼
                                        llm.stage_f = F
                                               │
                                               ▼
                                        llm.generate (end)

测试目的：
  B 零 yield 时，D 因数据不全理应不激活。
  问题在于：D 不激活 → D 不 yield → D 的直接下游 E 也没数据来；
         E 不激活 → E 不 yield → F 也没数据来。
  no-fanout 兜底只在"发送数据时无下游"触发一次（D 那一层），
  对 E、F 而言它们压根没收到任何信号，连 no-fanout 分支都不会进入。

  观察点：
    (a) graph_call 是否能 finish（或超时 hang）；
    (b) merge_input / stage_e / stage_f 的 activation_count；
    (c) graph_call 内部的 pending_rids 是否被正确清理（no-fanout 检测是否生效）。

  若 graph_call 超时 hang，则证明现有兜底在深层下游场景下不足，必须补级联传播；
  若 graph_call 能 finish 且下游激活全为 0，则证明兜底充分，当前行为可接受。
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

# A：preprocess 产 to_b 给间接分支、direct_rid 直连 D
to_b, direct_rid = entry.preprocess(
    inputs=[text, round_id, hash_id],
    global_parameters=[history_info],
)

# B：间接分支（测试时空返回）
emb_b = llm.branch_b(
    inputs=[to_b],
    global_parameters=[history_info],
)

# D：汇聚点
extend_len = llm.merge_input(
    inputs_or=[
        [direct_rid, emb_b],
    ],
    global_parameters=[history_info],
    load_balance=SessionLoadBalance(),
)

# E：D 的下游
stage_e_out = llm.stage_e(
    inputs=[extend_len],
    global_parameters=[history_info],
    load_balance=SessionLoadBalance(),
)

# F：E 的下游
stage_f_out = llm.stage_f(
    inputs=[stage_e_out],
    global_parameters=[history_info],
    load_balance=SessionLoadBalance(),
)

# 终端 generate：消费 F 的输出和 max_new_tokens
output_text, output_tokens, decode_finish, step = llm.generate(
    inputs_or=[[stage_f_out, max_new_tokens]],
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
