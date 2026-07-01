"""activate_by_count 跨-OR-group AND：**同一上游 src 喂多个 OR-group** 的回归图。

这是 ``activate_by_count_cross_group.py`` 漏测的形态，也是真机 ``graph_generate.py``
里 ``diffusion.generate_image`` 真正踩的坑：上游 ``llm.parse_request`` **同时**喂
  - group0 的 ``full_text_ids``（frame 0，先到）
  - group1 的 ``diffusion_params`` / ``input_extra_infos``（**最后一帧**，后到）

老 ``can_fire`` 按 **上游 src 粒度** 判：parse_request 因 ``full_text_ids`` 满足即被
判 "satisfied"，于是 merge 在 ``diffusion_params`` 到达前就 fire，下游 diffusion 拿
默认 steps=50/seed=0（CFG 也丢）。原跨-group 测试给每组各自独立 src，src 粒度
恰好等价 group 粒度，放过了这个 bug。

本图用 ``multisrc`` 一个节点同时产出 ``primary``（group0）与 ``gate``（group1），
且分两帧 yield（primary 先、gate 后）。修复后（字段粒度闸门）merge 必须等
``primary`` ∧ ``primary_emb`` ∧ ``gate`` 三字段全到齐才 fire **一次**。
"""

from omni_flow.control_flow.graph.graph_define import (
    Role, Graph, Placeholder, SessionLoadBalance,
)

worker = Role(launch_order=0)
entry = Role(launch_order=1)

req = Placeholder()

# multisrc：**一个**节点产出两个字段，分别喂 merge 的两个不同 OR-group。
#   - primary → group0（与 primary_emb 组成 2 前驱 AND 组）
#   - gate    → group1（单字段组；类比 [diffusion_params, input_extra_infos]）
# 测试侧 forward 分两帧 yield（primary 先、gate 后），复刻 parse_request 把
# diffusion_params 放到最后一帧才发的时序。
primary, gate = worker.multisrc(inputs=[req])

# group0 的 AND partner：另一个前驱，类比 get_embedding 的 full_text_emb。
primary_emb = worker.embsrc(inputs=[req])

# 可选组：阈值 0，缺席/UNREACHABLE 不应卡门（类比 image_embeds:0）。
opt = worker.optsrc(inputs=[req])

result = worker.merge(
    inputs_or=[
        [primary, primary_emb],   # group0：2 前驱（multisrc + embsrc）
        [gate],                   # group1：multisrc（与 group0 **同 src**，后到）
        [opt],                    # group2：可选（阈值 0）
    ],
    activate_by_count={
        "primary": 1,
        "primary_emb": 1,
        "gate": 1,
        "opt": 0,
    },
    load_balance=SessionLoadBalance(),
)

entry._graph_call(
    name="send_request",
    inputs=[req],
    wait_outputs=[result],
)

graph = Graph(roles=[entry, worker], global_parameters=[])
