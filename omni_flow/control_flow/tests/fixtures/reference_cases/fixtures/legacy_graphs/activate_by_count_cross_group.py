"""activate_by_count 跨-OR-group AND 汇聚测试图（回归屏障，忠实复刻 generate_image 形态）。

复刻 ``examples/hunyuan_image3_pipeline/e2e/graph_generate.py`` 里
``diffusion.generate_image`` 的真实结构：sink 节点
  - **是 SLB 节点**（load_balance=SessionLoadBalance）——这是上一版旁路方案
    漏测、放过 bug 的关键；SLB 有「group 落定」机制，必须每个 OR-group 都
    fire 或 dead 落定才推进；
  - **混合 group**：主数据组有 2 个直接前驱（has_bucket=True，走桶路径），
    旁路组只有 1 个前驱（has_bucket=False，走直连路径）——两路必须收进同一
    节点级累积才能正确 AND。

sink 节点 ``merge``：
  - group 0 ``[primary_a, primary_b]``：**2 个前驱**（srcA + srcB），桶组；
    类比 generate_image 的 [full_text_ids, full_text_emb]（parse_request +
    get_embedding 两前驱）。
  - group 1 ``[side]``：**1 个前驱**（sidesrc），直连组，会先到；
    类比 [sampling_params, input_extra_infos]（parse_request 单前驱直连）。

activate_by_count={primary_a:1, primary_b:1, side:1}：三字段全到齐才 fire 一次。

修复前（v2 跨组 OR + 直连先 fire）：side 组先 fire 一次（缺 primary_*）→
对应真机 generate_image 拿 input_ids=None。修复后（abc-merge 单桶）：等三字段
全齐 fire 一次。
"""

from omni_flow.control_flow.graph.graph_define import (
    Role, Graph, Placeholder, SessionLoadBalance,
)

worker = Role(launch_order=0)
entry = Role(launch_order=1)

req = Placeholder()

# 旁路组字段：单前驱 sidesrc，直连组（has_bucket=False），先到。
side = worker.sidesrc(inputs=[req])

# 可选组字段：单前驱 optsrc，静态阈值 0（类比 generate_image 的 image_embeds:0）。
# t2i 无 cond image 时该 src 空产出 → UNREACHABLE；阈值 0 = 可选，不应阻塞 merge。
opt = worker.optsrc(inputs=[req])

# 主数据组字段：2 个前驱（srcA + srcB）→ 桶组（has_bucket=True）。
# 两路各贡献一个字段到 merge 的 group 0，构成 2-predecessor join。
primary_a = worker.srcA(inputs=[req])
primary_b = worker.srcB(inputs=[req])

# merge：SLB 汇聚点，三个 OR-group（一桶两直连），activate_by_count 含必需+可选。
result = worker.merge(
    inputs_or=[
        [primary_a, primary_b],   # group 0：2 前驱桶组（后到）
        [side],                   # group 1：单前驱直连组（先到，不应单独触发 forward）
        [opt],                    # group 2：单前驱直连可选组（阈值 0，缺席/UNREACHABLE 不阻塞）
    ],
    activate_by_count={
        "primary_a": 1,
        "primary_b": 1,
        "side": 1,
        "opt": 0,                 # 可选：t2i image 缺席时不卡门
    },
    load_balance=SessionLoadBalance(),
)

entry._graph_call(
    name="send_request",
    inputs=[req],
    wait_outputs=[result],
)

graph = Graph(roles=[entry, worker], global_parameters=[])
