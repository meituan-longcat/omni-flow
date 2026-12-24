"""最小图：graph_call 终点（wait/finish sink）组是**多生产者** join。

preprocess 分叉出两条 branch，graph_call 的 wait_outputs_or / finish_flags_or
各自的唯一 OR 组都引用**两个不同上游**：

  wait_0   = [branch_x.x,       branch_y.y]        ← 2 producers → JOIN → 有桶
  finish_0 = [branch_x.x_done,  branch_y.y_done]   ← 2 producers → JOIN → 有桶

这正是"多生产者终点 join"场景：桶 fire 后必须 push 一条 GraphCallResult，
而不能走 _run_forward（GraphCallNode 无 forward_fn → 0-yield UNREACHABLE → 丢结果）。
无 load_balance（非 SLB）、无 loop，单 yield，确定性收敛。
"""
from omni_flow.control_flow.graph.graph_define import (
    Role, Graph, Placeholder,
)

llm = Role(launch_order=0)
entry = Role(launch_order=1)

text = Placeholder()

a, b = entry.preprocess(inputs=[text])

x, x_done = llm.branch_x(inputs=[a])
y, y_done = llm.branch_y(inputs=[b])

entry._graph_call(
    name="send_request",
    inputs=[text],
    wait_outputs_or=[
        [x, y],
    ],
    finish_flags_or=[
        [x_done, y_done],
    ],
)


graph = Graph(
    roles=[
        entry,
        llm,
    ],
    global_parameters=[],
)
