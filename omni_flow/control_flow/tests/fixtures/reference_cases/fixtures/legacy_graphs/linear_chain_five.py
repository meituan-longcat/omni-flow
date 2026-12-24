r"""
线性五节点链（异常/空返回场景测试图）

结构：
    entry.preprocess = A
          │
          ▼
    llm.stage_b = B
          │
          ▼
    llm.stage_c = C
          │
          ▼
    llm.stage_d = D
          │
          ▼
    llm.generate = 终端

A → B → C → D → generate

典型用途：
  - 场景 2 深链中段空返回：C 或 D 空返回时，下游是否全部 0 激活 + gc finish；
  - 场景 3 任意位置异常：各层抛异常时 gc 是否快速失败 / 是否 hang；
  - 终端节点（generate）异常：gc 必须在合理时间内以 error 结束，不能 30s 超时。

graph_call 出口保持与其他测试图对齐（wait_outputs + finish_flags_or）。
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

# A: preprocess
to_b = entry.preprocess(
    inputs=[text, round_id, hash_id],
    global_parameters=[history_info],
)

# B → C → D 线性链
out_b = llm.stage_b(
    inputs=[to_b],
    global_parameters=[history_info],
    load_balance=SessionLoadBalance(),
)
out_c = llm.stage_c(
    inputs=[out_b],
    global_parameters=[history_info],
    load_balance=SessionLoadBalance(),
)
out_d = llm.stage_d(
    inputs=[out_c],
    global_parameters=[history_info],
    load_balance=SessionLoadBalance(),
)

# 终端 generate：消费 D 的输出 + max_new_tokens
output_text, output_tokens, decode_finish, step = llm.generate(
    inputs_or=[[out_d, max_new_tokens]],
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
