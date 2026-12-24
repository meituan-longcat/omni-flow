r"""
空返回间接分支菱形（回归屏障）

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
                                        llm.generate

A → (direct_rid, to_b) → {D 直连; B 间接} → D

关键语义（OR group [direct_rid, emb_b] = AND 关系，两字段必须都到齐）：
  B 零 yield 时：
    * A 已发出直连数据（active_path = {A→D}）；
    * B 在 post-loop 循环中发 wait_path=[] 不可达通知给 D；
    * D 数据不全（emb_b 永远不会来）→ 不应被激活；
    * D 不激活 → 不 yield → generate 没输入 → generate 也不激活；
    * graph_call 通过 no-fanout 兜底机制（pending_rid_set 清空）正常 finish。

"完成但不触发"的正确语义：
  (a) graph_call 能正常 finish（不 hang）；
  (b) merge_input activation_count == 0（数据不全，拒绝错误激活）；
  (c) 下游 generate activation_count == 0（级联不激活）。

对比参考 diamond_empty_return_deep_chain.py（更深的下游链），
同样验证 no-fanout 兜底在多层下游场景下的正确性。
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

# A：一份给 B 作为间接分支输入，一份直连 D
to_b, direct_rid = entry.preprocess(
    inputs=[text, round_id, hash_id],
    global_parameters=[history_info],
)

# B：间接分支（测试时配置为空返回，零 chunk）
emb_b = llm.branch_b(
    inputs=[to_b],
    global_parameters=[history_info],
)

# D：汇聚点，同一 OR group 等 direct + emb_b
extend_len = llm.merge_input(
    inputs_or=[
        [direct_rid, emb_b],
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
