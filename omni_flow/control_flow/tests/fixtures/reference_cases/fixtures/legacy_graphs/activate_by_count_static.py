"""activate_by_count 静态阈值测试图（§4.7-count）。

merge 节点是汇聚点（三个直接前驱 encoder + prep + optsrc），声明 activate_by_count：
  - emb 阈值 2：来自 encoder 的 per-frame fan-out，攒够 2 帧才触发；
  - meta 阈值 1：来自 prep，每轮 1 个；
  - opt  阈值 0：来自 optsrc，可选字段、缺席不阻塞。
每个 count 字段来自独立 src（对应独立 slot），与 hunyuan 真实用法一致
（同 slot 多字段时阈值相同）。用于验证 slot_count_thresholds 字段→slot 映射。
"""

from omni_flow.control_flow.graph.graph_define import (
    Role, Graph, Placeholder,
)

worker = Role(launch_order=0)
entry = Role(launch_order=1)

req = Placeholder()

# encoder：per-frame 出 emb
emb = worker.encode(inputs=[req])
# prep：出 meta（每轮 1 个）
meta = worker.prep(inputs=[req])
# optsrc：出 opt（可选）
opt = worker.optsrc(inputs=[req])

# merge：汇聚点，按数量阈值触发
result = worker.merge(
    inputs_or=[
        [emb, meta, opt],
    ],
    activate_by_count={
        "emb": 2,    # 攒够 2 帧
        "meta": 1,   # 每轮 1 个
        "opt": 0,    # 可选，缺席不阻塞
    },
)

entry._graph_call(
    name="send_request",
    inputs=[req],
    wait_outputs=[result],
)

graph = Graph(roles=[entry, worker], global_parameters=[])
