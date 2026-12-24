"""
串联嵌套菱形场景图

    entry.send_request
         │
         ▼
    entry.preprocess  ──────┐          (A: 外层菱形的源)
         │                  │
    ┌────┴────┐             │
    ▼         ▼             ▼
  llm.b1    llm.c1       (direct)      (两条独立间接路径 + 一条直连)
    │         │             │
    └────┬────┴─────────────┘
         ▼
    llm.merge1          ───────┐       (M: 外层菱形汇聚点 = 内层菱形的源)
         │                     │
    ┌────┴────┐                │
    ▼         ▼                ▼
  llm.d2    llm.e2          (direct)   (内层也有两条独立间接路径 + 一条直连)
    │         │                │
    └────┬────┴────────────────┘
         ▼
    llm.merge2                          (N: 内层菱形汇聚点)
         │
         ▼
    llm.generate                        (出口)

关键点：
  - 外层菱形 (entry.preprocess → llm.merge1) 的汇聚点 llm.merge1，
    同时是 内层菱形 (llm.merge1 → llm.merge2) 的源。
  - 两个菱形都是 "1 直连 + 2 独立间接路径" 结构，ECC 各自为 2。
  - 修复若在任一层失效，都会导致对应汇聚点提前触发/字段缺失。
  - 修复若发生跨层串扰（例如内层 ECC 把外层 ctrl 计入），计数会错，
    汇聚点无法激活或重复激活，用作回归屏障。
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

# ───── 外层 A 源 ─────
to_b1, to_c1, direct1 = entry.preprocess(
    inputs=[text, round_id, hash_id],
    global_parameters=[history_info],
)

# 外层两条独立间接路径
emb_b1 = llm.b1(
    inputs=[to_b1],
    global_parameters=[history_info],
)
emb_c1 = llm.c1(
    inputs=[to_c1],
    global_parameters=[history_info],
)

# ───── 外层汇聚点 = 内层 A 源 ─────
# merge1 一次性产出：用于内层直连的 direct2，加上发给内层两条间接分支的 to_d2 / to_e2
to_d2, to_e2, direct2 = llm.merge1(
    inputs_or=[
        [direct1, emb_b1, emb_c1],
    ],
    global_parameters=[history_info],
    load_balance=SessionLoadBalance(),
)

# 内层两条独立间接路径
emb_d2 = llm.d2(
    inputs=[to_d2],
    global_parameters=[history_info],
)
emb_e2 = llm.e2(
    inputs=[to_e2],
    global_parameters=[history_info],
)

# ───── 内层汇聚点 ─────
extend_len = llm.merge2(
    inputs_or=[
        [direct2, emb_d2, emb_e2],
    ],
    global_parameters=[history_info],
    load_balance=SessionLoadBalance(),
)

# 下游出口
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
