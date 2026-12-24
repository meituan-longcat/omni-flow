# OLD 复用与现行实现矩阵

状态：随当前单栈实现维护，不是待办清单，也不授权恢复已删除的平行控制面。

## 1. 依据与边界

本矩阵同时受以下来源约束：

1. `/home/dongjingfu/code/sequence-dependency-semantics.md`：token path、前缀匹配、LCP、ABC 与顺序语义。
2. `/home/dongjingfu/code/一些重构的要求.txt`：显式前驱链、信号边界、结果封口和兼容能力。
3. `/home/dongjingfu/code/cancel.txt`：session/GC 取消、interface hook 与 Redis endpoint 发现。
4. commit `78b91d83133de7f12c80e80259079616d4009694`：上述公开取消、错误传播和 finalize 行为的迁移基线。

OLD 只用于识别可复用的外围能力和公开行为。当前 `omni_flow/control_flow` 是唯一运行时；不得恢复旧 controller/bucket/activity 栈，也不得恢复已删除的 cancel store、Lua、durable outbox、participant registry、distributed lifecycle 或 CancelEnvelope wire family。

## 2. 复用矩阵

| 能力 | OLD 可复用部分 | 当前落点 | 现行约束 |
|---|---|---|---|
| DSL / GraphParser | 图声明、name map、passthrough、config、生产图结构 | `graph/` | 编译为字段敏感 GroupPlan/JoinScope；不复用旧 BucketId/diamond roots。 |
| Role / Entry facade | import path、graph-call 参数、callback、RequestMeta/GraphCallResult 形状 | `roles/` | Role 是兼容边界；engine/runtime 不接收旧 FrameMessage。 |
| 服务发现与 LB | ServiceRegistry、角色地址、RR/Broadcast 候选 | `discovery/`、`transport/routing.py` | 业务 route 使用 transport canonical cache；取消 endpoint 使用独立 active-interface snapshot。 |
| ZMQ / IPC / HTTP 外壳 | server 生命周期、请求发送、TensorMeta 编解码 | `transport/`、`roles/role.py` | typed protocol；取消不进入数据图。 |
| 远端懒建 context | 首条 typed 消息触发 request-scoped bootstrap | `ControlFlowEngine.bootstrap_remote_handler` | 只建 token-path reducer/context；连续本地 idle 达 TTL 后自行回收，与基线一致。 |
| MemoryManager / global params | acquire/renew/release、preload subscriber、tmp cache | Role pre-finish finalizer | cleanup 失败晋升 FAILED；首个结构化错误保持稳定。 |
| batching | Dynamic/Continue batching 的业务调度 | `support/` 与 Role wrapper | cancellation fence 后丢弃目标成员迟到输出；不跨 GC 误伤。 |
| timeline / tracing | 配置、span、跨线程绑定 | `timeline/`、`function_tracing` | 观测异常不得改变业务结果。 |
| session FIFO | 同 session 请求串行及 cancel_pre_call 触发点 | `runtime/gc_scheduler.py`、Role pre-call | PARTIAL、控制面失败或 receipt failures 必须阻止新 admission。 |
| GC/session cancel | OLD active GC ID、tombstone、interface endpoint 时序 | ServiceRegistry + `roles/cancellation.py` + Role | marker 先于一次 endpoint snapshot；无 durable outbox/ACK 表。 |
| interface hook | `cancel_<interface>` 命名和 legacy `(session_id, gc_id)` | `roles/cancellation.py` | typed/legacy 校验、同 cancel_id/request/interface 一次；stale endpoint 不调用。 |
| forward error | exception 转图调用错误、首错优先 | `execution/engine.py`、`runtime/activity.py` | payload 含 type/message/error_msg/traceback，远端到 owner，后错不覆盖。 |
| terminal priority | OLD finalize 的 `cancel > error > empty/normal` | `GraphLifecycle` | 冻结前可晋升；不是 first-writer-wins。 |
| result termination | OLD fail/cancel 返回 error，正常无业务 finish 时合成 system finish | `ResultStream`、Role consumer | success/empty 唯一 SYSTEM_FINISH；fail/cancel 唯一 ERROR、零 SYSTEM_FINISH。 |

## 3. 明确删除且不得恢复的机制

- `cancel/store.py`、`cancel/redis_store.py`、`cancel/outbox.py` 及 cancel Lua 脚本。
- `runtime/distributed_lifecycle.py` 与平行 participant/ACK 状态机。
- transport CancelEnvelope/CancelAck message family、codec 和 handler。
- 旧 `ActivityTracker` 固定轮询、FrameMessage ctrl_kind、ARRIVED/SLOT_EOS/UNREACHABLE 混合协议。
- 仅测试引用、生产未装配的“未来可靠取消”骨架；测试不能成为保留死机制的理由。

删除这些机制不等于删除取消可靠性要求。当前可靠性边界是：Redis tombstone + endpoint snapshot；endpoint 第一阶段完成 hook/fence 后 ACK；public `wait=True` 再等待受跟踪 drain，后台失败必须进入 PARTIAL/failures。

## 4. 终态与错误兼容表

| 场景 | 最终公开序列 | 关键 payload |
|---|---|---|
| normal / empty | 既有业务结果（可为空）+ 一个 SYSTEM_FINISH | `terminal_status=SUCCEEDED` |
| forward / protocol / cleanup failure | 已提交业务结果 + 一个最终 ERROR | 首个 exception type、message、error_msg、traceback |
| user / session / pre-call cancel | 已提交业务结果 + 一个最终 ERROR | 非空 reason、`cancelled=true` |
| fail 后 cancel | 最终 ERROR 表示 cancel | cancel 覆盖 fail |
| cancel 后 fail | 最终 ERROR 仍表示 cancel | late fail 不覆盖 |
| empty 后 late cleanup fail | 最终 ERROR 表示 failure | freeze 前 success 可晋升 |

ERROR 与 SYSTEM_FINISH 都是 consumer 的终止结果；任何终止结果之后的业务帧都是协议错误。

## 5. 集群验收

- 首包可在真实 ZMQ 进程中 bootstrap 到唯一 remote context。
- RR replica 的 active hook endpoint 与实际执行实例一致。
- marker 必须先于 endpoint snapshot；迟到 interface 必须观察 tombstone 并 preempt。
- endpoint ACK 不等待可能形成 transport cycle 的完整 drain；第二阶段等待必须暴露后台错误。
- remote forward exception 的结构化首错到达 immutable result owner。
- success/empty 恰好一个最终 SYSTEM_FINISH；failure/cancel 恰好一个最终 ERROR 且零 SYSTEM_FINISH。
- 每个 GC 结束后 context、task、handler、bucket、lease、route 和 Role 资源归零。

## 6. 禁止的错误推论

- “代码曾存在或测试曾直接引用”不等于生产能力必须保留。
- “HTTP endpoint 已 accepted”不等于后台 engine drain 已成功。
- “第一个终态调用先到”不等于它拥有最高优先级。
- “ERROR 已生成”不允许提前结束 cleanup；最终 ERROR 只在 cleanup 与仲裁完成后封口。
- “SYSTEM_FINISH 是统一外壳”只对 success/empty 成立，不适用于 failure/cancel。
