r"""
同源嵌套菱形（全包含）场景图

结构：
              entry.preprocess = A  (两层菱形共同的源)
             / | | \   \
            ▼  ▼ ▼  ▼    ▼
         llm.b1 llm.c1 (direct_m) llm.g1  (direct_z)
            │    │       │         │        │
            └─┬──┴───────┘         │        │  ← 内层菱形 A→(b1,c1,direct_m)→merge_inner
              ▼                    │        │
         llm.merge_inner (= M)     │        │
              │                    │        │
              ▼                    │        │
         llm.f1                    │        │  ← 外层长路径 pre-sink
              │                    │        │
              └──────────┬─────────┴────────┘
                         ▼
                 llm.merge_outer (= Z)
                 OR: [direct_z, emb_f, emb_g]  ← 外层菱形：1 直连 + 2 独立间接
                         │
                         ▼
                 llm.generate

关键点：
  * A = entry.preprocess 同时驱动两个菱形：
      - 内层菱形：A → (b1, c1, direct_m) → merge_inner，1 直连 + 2 独立间接，ECC=2
      - 外层菱形：A → (direct_z, 长路径→f1, 直支→g1) → merge_outer，1 直连 + 2 独立间接，ECC=2
  * 内层菱形完整路径 A → b1 → merge_inner → f1 → merge_outer
    是外层长路径的严格子集（"全包含"）。
  * g1 是外层专属的辅助间接分支，不进入内层菱形，仅用于把外层也升级为多间接菱形，
    让外层 ECC 机制（expected_ctrl_count=2）被真实触发，形成可回归的 bug 屏障。
  * 外层对 merge_outer 的 terminal pre-sink 过滤必须只留 {f1, g1}：
      · merge_inner / b1 / c1 都在长路径上，但不是 "终端" pre-sink（仍需继续走到 f1）；
      · 若过滤失效误把它们计入 ECC，外层会无法汇聚或重复激活。
  * 内层对 merge_inner 的 ECC 只计 {b1, c1}，与外层 g1 无关。
  * 同源 + 全包含 + 双层多间接 的组合是回归屏障的最小形态。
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

# ───── 共源 A ─────
# 一次性产出：
#   to_b / to_c       内层两条间接分支输入
#   direct_m          内层直连字段
#   to_g              外层专属辅助间接分支输入
#   direct_z          外层直连字段
to_b, to_c, direct_m, to_g, direct_z = entry.preprocess(
    inputs=[text, round_id, hash_id],
    global_parameters=[history_info],
)

# 内层两条独立间接路径
emb_b = llm.b1(
    inputs=[to_b],
    global_parameters=[history_info],
)
emb_c = llm.c1(
    inputs=[to_c],
    global_parameters=[history_info],
)

# 外层专属辅助间接分支（不进入内层）
emb_g = llm.g1(
    inputs=[to_g],
    global_parameters=[history_info],
)

# ───── 内层汇聚 M ─────
# ECC=2 (pre-sinks = {b1, c1})
to_f = llm.merge_inner(
    inputs_or=[
        [direct_m, emb_b, emb_c],
    ],
    global_parameters=[history_info],
    load_balance=SessionLoadBalance(),
)

# 外层长路径延续：merge_inner → f1 → merge_outer
emb_f = llm.f1(
    inputs=[to_f],
    global_parameters=[history_info],
)

# ───── 外层汇聚 Z ─────
# 外层菱形：1 直连 direct_z + 2 独立间接（长路径 emb_f 与辅助分支 emb_g），ECC=2
extend_len = llm.merge_outer(
    inputs_or=[
        [direct_z, emb_f, emb_g],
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
