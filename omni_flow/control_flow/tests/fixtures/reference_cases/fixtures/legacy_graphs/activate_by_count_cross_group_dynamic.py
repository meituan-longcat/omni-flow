"""activate_by_count 跨-OR-group + 动态 count 测试图（回归屏障）。

复刻 ``graph_auto.py`` 里 ``generate_image`` 的动态 count 用法：sink 节点
多 OR-group，其中一个 data 字段用 **动态 count**——count 值是某上游节点的
**输出引用**（不是独立 Placeholder），同一个变量既进 OR-group 当数据字段、
又当 activate_by_count 的阈值来源（与 graph_auto.py 的 vit_count 用法一致：
``[image_embeds, vit_count]`` + ``activate_by_count={"image_embeds": vit_count}``）。

sink 节点 ``merge``：
  - group 0 ``[primary]``：静态阈值 1（主数据组）；
  - group 1 ``[opt, opt_count]``：``opt`` 的阈值由 ``opt_count`` 标量动态解析。

验证动态 count=0（t2i 无 image）时 opt 当可选不阻塞，merge 不 hang；
count=1（ti2i）时必须等 opt 到齐。
"""

from omni_flow.control_flow.graph.graph_define import (
    Role, Graph, Placeholder, SessionLoadBalance,
)

worker = Role(launch_order=0)
entry = Role(launch_order=1)

req = Placeholder()

# 主数据字段（静态阈值 1）
primary = worker.primarysrc(inputs=[req])

# 可选数据字段 opt + 它的动态 count 标量 opt_count（同一上游节点的两个输出）。
# opt_count 既进 group 1 当数据字段，又当 activate_by_count 的阈值来源——
# 与 graph_auto.py 的 vit_count 完全同构（变量名 == 到达字段名，gate 按该名查桶）。
opt, opt_count = worker.optsrc(inputs=[req])

result = worker.merge(
    inputs_or=[
        [primary],          # group 0：主数据（静态阈值 1）
        [opt, opt_count],   # group 1：可选数据 + 动态 count 标量
    ],
    activate_by_count={
        "primary": 1,
        "opt": opt_count,   # 动态阈值：由 opt_count 标量解析（t2i 场景=0）
    },
    load_balance=SessionLoadBalance(),
)

entry._graph_call(
    name="send_request",
    inputs=[req],
    wait_outputs=[result],
)

graph = Graph(roles=[entry, worker], global_parameters=[])
