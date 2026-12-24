"""多模态 fan-out → 多个【汇聚桶】OR-group 喂同一个 SLB 节点（复现 TI2T 卡死）。

拓扑（对齐 hunyuan e2e graph_understand 的 text / vit / vae 三路）::

    entry.preprocess  ── 多次 yield，按 modality 切帧 ──┐
        ├─[text 帧: text_ids]──────────────────────────► llm.embed ──┐
        ├─[a 帧: a_img, hash_id, pad]──► llm.enc_a ──(a_emb)────────┐ │
        └─[b 帧: b_img, hash_id, pad]──► llm.enc_b ──(b_emb)──────┐ │ │
                                                                  ▼ ▼ ▼
    llm.merge(SLB, inputs_or=[
        [request_step],                       # 直连组
        [text_ids, text_emb, max_new_tokens], # text 帧汇聚桶（preprocess + embed 两前驱）
        [hash_id, pad, a_emb, max_new_tokens],# a 帧汇聚桶（preprocess + enc_a 两前驱）
        [hash_id, pad, b_emb, max_new_tokens],# b 帧汇聚桶（preprocess + enc_b 两前驱）
    ])  → extend_len → llm.generate → send_request.wait

关键：text / a / b 三个 OR-group **都是汇聚桶**（各有 2 个直接前驱）。多 yield 源
的不同帧只命中其中一个组，其余两个汇聚桶组在该帧必须落定，SLB 才能逐帧推进。
若框架对"per-seq 分裂桶的没命中边"只发软 PARTIAL（汇聚桶 no-op），这两个组永远
落定不了 → SLB 卡在第 0 帧 → 永远到不了 decode 帧。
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

input_request = Placeholder()

# 源：按 modality 多次 yield（text / a / b 帧）。
request_step, text_ids, hash_id, pad, a_img, b_img, max_new_tokens = llm.preprocess(
    inputs_or=[[input_request]],
)

# text 路径：text_ids → embed（与编码器解耦）。
text_emb = llm.embed(inputs=[text_ids])

# 两条独立编码器路径（对应 vit / vae）。
a_emb = llm.enc_a(inputs=[a_img])
b_emb = llm.enc_b(inputs=[b_img])

# SLB 汇聚节点：4 组。text/a/b 各是 2-前驱汇聚桶；request_step 是直连组。
prefix_len, recompute_len, extend_len = llm.merge(
    inputs_or=[
        [request_step],
        [text_ids, text_emb, max_new_tokens],
        [hash_id, pad, a_emb, max_new_tokens],
        [hash_id, pad, b_emb, max_new_tokens],
    ],
    global_parameters=[history_info],
    load_balance=SessionLoadBalance(),
)

output_text, output_tokens, decode_finish, step = llm.generate(
    inputs_or=[
        [prefix_len, recompute_len],
        [prefix_len, extend_len, max_new_tokens],
    ],
    global_parameters=[history_info],
    load_balance=SessionLoadBalance(),
)

entry._graph_call(
    name="send_request",
    inputs=[input_request],
    wait_outputs=[output_text, output_tokens, step],
)


graph = Graph(
    roles=[entry, llm],
    global_parameters=[history_info],
)
