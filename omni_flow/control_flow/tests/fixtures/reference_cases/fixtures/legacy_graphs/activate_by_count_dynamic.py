"""activate_by_count 动态阈值测试图（§4.7-count）。

merge 是汇聚点。emb 的数量阈值由动态 count 字段 vit_count 决定（运行期标量）：
  - t2i：vit_count=0 → emb 可选，缺席不阻塞；
  - ti2i：vit_count=N → 攒够 N 帧 emb 才触发。
契约：动态 count 字段（vit_count）必须同时出现在 inputs_or 里，成为桶的 slot。
用于验证 CompiledGraph.slot_dynamic_count 的 data-slot → count 字段映射。
"""

from omni_flow.control_flow.graph.graph_define import (
    Role, Graph, Placeholder,
)

worker = Role(launch_order=0)
entry = Role(launch_order=1)

req = Placeholder()

# encoder：per-frame 出 emb
emb = worker.encode(inputs=[req])
# prep：算出动态数量 vit_count（运行期标量）
vit_count = worker.prep(inputs=[req])

# merge：emb 的阈值由 vit_count 动态决定
result = worker.merge(
    inputs_or=[
        [emb, vit_count],     # vit_count 也在 inputs_or 里 → 成为桶的 slot
    ],
    activate_by_count={
        "emb": vit_count,     # 动态：阈值 = vit_count 的运行期值
    },
)

entry._graph_call(
    name="send_request",
    inputs=[req],
    wait_outputs=[result],
)

graph = Graph(roles=[entry, worker], global_parameters=[])
