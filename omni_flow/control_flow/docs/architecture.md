# Control Flow source and ownership map

## Crates and source layout

`core/Cargo.toml` builds `src/lib.rs` as `omni-flow-control-core`. Native callers
reuse this crate. Its optional `python` feature enables the PyO3 adapters.
The package-level `Cargo.toml` builds framework Python integration from
`bindings/lib.rs`; it has no application/example dependencies. The standalone
`extension-module` feature owns the Python entrypoint, while `python` exposes
registration for static composition. `examples/native_bundle` links the framework
and business crates into the full application module, retaining one registry and
one physical-drain authority. The root workspace owns `Cargo.lock`.

| Source | Responsibility | Primary regression evidence |
| --- | --- | --- |
| `graph/` | Graph capture values, compilation, topology and collection | `tests/graph_*.rs`, `test_python_graph_*.py`, frozen graph fixtures |
| `protocol/` | IDs, path tokens, ordering and wire events | `tests/protocol_parity.rs`, `test_python_protocol_values.py`, compatibility runner |
| `runtime/` | Reducer state, readiness, contributions, work and lease ledgers | `tests/runtime_ledgers.rs`, `test_python_runtime_*.py`, module unit tests |
| `execution/` | Drive reducers, inbound activation, scheduling and remote retirement | Module fence/reader/tail tests, `test_python_execution.py` |
| `roles/` | Graph-call owner, admission, result consumption, cancellation, resource lifetime, startup/shutdown and native request orchestration | Module unit tests, `tests/role_lease_boundary.rs`, `test_native_graph_origin.py`, `test_native_http.py`, `test_python_shutdown.py` |
| `transport/` | Delivery, ACK, pending/inflight ownership, memory/network transport and RPC | `tests/rpc.rs`, `tests/native_network.rs`, `tests/native_memory.rs`, public transport SDK tests |
| `discovery/` | Redis registry, routing, load balancing and incarnation verification | `tests/discovery.rs`, discovery/route SDK tests |
| `observability/` | Timeline, profiler and HTTP observation | `tests/observability*.rs`, observability SDK tests |
| `support/` | Shared bounded admission, batching, deadlines and completion helpers | Module tests and batching/session-lock SDK tests |
| `bindings/` | PyO3 value conversion, business callback adapters and SDK registration | `tests/test_python_*.py`, native HTTP/ABI tests |
| `error.rs` | Shared protocol/runtime/business error carriers | Error propagation tests across the above boundaries |
| `sdk/` | Python-facing graph and business adapters | SDK regressions and example integration tests |

Binding files retain the `python_*` module names, declared by explicit paths in
`lib.rs`. This keeps existing Rust references and public lease types stable while
separating bindings from mechanism sources. Subordinate binding files and
`transport/python_public_transport/scope_tests.rs` move with their owners. New scheduling
or lifetime mechanisms belong in native domain modules, not in bindings or SDK.

## Request lifecycle

1. Graph capture and compilation produce a native plan. Python may execute graph
   source and supply opaque business values; it does not own a parallel reducer.
2. A role graph-call owner performs admission and preparation. Default HTTP routes
   enter the native owner directly; actual custom handlers use the same graph-call
   boundary through their business callback.
3. Execution drives runtime reducers and dispatches work through transport.
   Discovery resolves endpoints. Input/output adapters preserve value identity
   and MM ownership while converting wire and native representations.
4. Business CPU/GPU work runs through the shared compute/bridge contract.
   Request-time MM IO and capacity waits use Rust owned futures; Python awaits
   these futures instead of moving synchronous MM waits to workers.
5. Result iteration holds a borrow until the consumer advances or closes.
   Delivery ACK, callback completion and resource retirement are distinct events.
6. Cancellation/deadline/shutdown signals stop new work but retain physical IO
   and callback fences. The graph-call owner completes drain before releasing
   resources and admission. A cancelled waiter is not proof of physical release.

Shared completion and callback facilities live in
`omni_flow/utils/native_runtime`.
Control Flow must not create another event-loop, executor or lifetime authority.
Cross-library native implementation bindings use the versioned ABI; linked Rust
crate calls and dynamic-library ABI boundaries are different contracts.

## Python boundary and remaining scope

`src/bindings/` is Rust code, but its calls into Python are still language
crossings. `sdk/` retains source capture, business callbacks, async iterator and
ContextVar adaptation, startup integration and external Python value handling.
Their presence is not evidence that inference is entirely Rust. Async lifecycle
mailboxes and explicit low-level synchronous callback adapters require their
existing cancellation, task-context and physical-completion tests.

The async-only request IO contract applies to shared paths and example business
interfaces. Actual model CI coverage is separate from source migration coverage;
this audit does not certify untested model integrations.

## Removed package and test fixtures

The former legacy `omni_flow/control_flow_rust` and `omni_flow/control_flow_api`
package names have been retired and consolidated into `omni_flow/control_flow`.
The production import guard checks directory absence and rejects old imports.
Historical tests in `tests/fixtures/reference_cases` remain immutable test input
for explicit adapters. They are excluded from normal pytest discovery, so a
plain pytest pass does not cover historical compatibility or model integration.
See [validation](../tests/README.md) for commands and coverage limits.


## Execution module boundaries

`execution/engine/mod.rs` declares shared owner state and wires its implementation
modules. All modules implement the same `ControlFlowEngine`/`GraphCallContext`;
there is no duplicated registry, cancellation owner or resource lifecycle.

| File | Boundary |
| --- | --- |
| `lifecycle.rs` | Construct the engine; reserve, initialize, register and retire origin/remote contexts |
| `context.rs` | Activity accounting, resource borrows, result observations and completion waiters |
| `activation.rs` | Source and activation admission, business dispatch and completion |
| `delivery.rs` | Prepare routes/frames, announce work, publish DATA and retain physical ACKs |
| `completion.rs` | Result publication, cancellation fence, terminal freeze and physical cleanup tail |
| `transport.rs` | Explicit execution-to-transport contract; also re-exported at the existing public paths |
| `inbound.rs`, `remote_retirement.rs` | Ingress ownership and remote idle retirement |
| `engine_tests.rs`, `*_contract_tests.rs` | Regression scenarios; existing test module names remain stable |

The existing callback workers now live in `support/worker.rs`. Transport and
bindings import that shared module rather than reaching inside engine state.
This move does not create another executor or migrate blocking work to an IO loop.
Unknown synchronous Rust callbacks remain isolated; native IO uses owned futures.

`bindings/` mirrors domain responsibilities in `graph/`, `protocol/`, `runtime/`,
`execution/`, `roles/`, `transport/`, `http/`, `payload/`, `discovery/` and
`observability/`. Registration glue remains at its root. Rust module names and
Python exports are unchanged; `lib.rs` records the source mapping explicitly.

## Release scheduling admission

The optional `ResourceScheduler` hook schedules a continuation, not physical MM
work. Its invocation may happen inline. The continuation awaits a native
acceptance receipt before release phases start. A rejected or panicking submit
completes the existing release flight with an error; even a job invoked or retained
before rejection cannot start MM IO. Successful submission transfers responsibility
for invoking the job exactly once. Default native release bypasses this optional
hook and introduces no extra acceptance wait.

## 功能目录导航（第二轮整理）

物理目录按功能组织，Rust 的公开模块路径保持稳定。`roles/mod.rs`、`transport/mod.rs`
用显式 `#[path]` 声明记录对应关系，避免让调用方因源码搬迁而更换 API。
不增加第二套对象、生命周期 owner 或调度层。

| 目录 | 文件与职责 | 不承担的职责 |
| --- | --- | --- |
| `execution/engine/` | `mod.rs` 定义共享状态；`lifecycle` 管理 context；`activation` 调度；`delivery` 发送；`completion` 收尾；`context` 查询/借用；`inbound` 接纳；`remote_retirement` 远端退役 | 不复制 runtime reducer |
| `execution/engine/tests/` | engine、reader/fence/tail、remote-retirement 行为测试，与同一 owner 的实现相邻 | 不充当运行时实现 |
| `roles/graph_call/` | `owner` 启动/等待/取消 graph call；`service` 暴露原生服务；`admission_probe` 接纳；`session_serial` 会话串行 guard | 不抢占结果消费者的 borrow |
| `roles/cancellation/` | coordinator 聚合取消回执，state 记录取消状态，hooks 绑定真实业务取消，ordered_cache 保存有界记录 | 取消接纳不等于资源已经释放 |
| `roles/resources/` | manager 管理 release flight；lease、lease_boundary、subscribers 管理租约和订阅生命周期边界 | MM 分配/缓存权威仍在 Data Flow |
| `roles/lifecycle/` | config 解析通用配置，startup 处理启动依赖，shutdown 协调排空 | 不按模型选择机制 |
| `roles/entry/` | 共用的 HTTP/OpenAI 协议导出与 realtime 适配/队列 | HTTP 协议实现属于 Compute Flow Entry |
| `transport/delivery/` | wire codec、ACK、pending/inflight、retention | 不把进度帧当作最终 ACK |
| `transport/routing/` | endpoint 编号、路由选择 | 服务发现的数据权威属于 discovery |
| `transport/backends/` | network/memory 实现、engine adapter、local attempt | 复用同一 ACK/背压/取消契约 |
| `transport/lifecycle/` | handler 注册、registration rollback、关闭/退役 | 不另建 graph owner |
| `transport/rpc/` | RPC server、client、HTTP 适配及 codec 测试 | 协议握手不绕过物理完成 fence |

此前拆出的 execution 实现文件现在全部位于 `engine/`；上方 execution 文件表中的
文件名均相对于该目录，`transport.rs` 仍位于 `execution/`，表达独立的传输契约。

```mermaid
flowchart TD
    SDK[Python 图声明 / 业务适配] --> Graph[graph 编译]
    Entry[Compute Flow Entry / 自定义入口] --> Owner[roles/graph_call 原生 owner]
    Graph --> Owner
    Owner --> Engine[execution/engine]
    Engine --> Reducer[runtime reducer / ledger]
    Engine --> Delivery[transport delivery / lifecycle]
    Delivery --> Backend[network / memory / RPC]
    Backend --> Callback[共享业务 callback bridge]
    Owner --> Resources[roles/resources]
    Resources --> MM[Data Flow 原生异步 IO]
    Cancel[roles/cancellation] --> Owner
    Cancel --> Engine
    Engine --> Results[结果消费 ACK / 物理 drain]
    Results --> Resources
```

## 修改某项功能时的入口

- 图定义和编译规则：先看 `graph/`，再看 `bindings/graph/` 和 `sdk/graph.py`。
- graph-call 准入、结果消费、取消超时：先看 `roles/graph_call/` 和 `execution/engine/`，再沿 `roles/cancellation/`、`resources/` 核实物理完成。
- DATA 丢失、重复或背压：先看 `transport/delivery/` 与 `lifecycle/`，再看具体 `backends/`，保留协议与所有权的共同测试。
- Python 业务覆写或 await 问题：先看实际 SDK 调用方和对应 `bindings/`，再看共享 `utils/native_runtime`，不新建 executor。
- 启动/停止失败：看 `roles/lifecycle/`；停止必须先排空业务与 IO，再停止基础设施。

Python 各文件的保留理由、已删除函数和动态入口详见 [Python 边界清单](python-boundary.md)。

本轮把根层文件数从 roles 24 个降为 2 个、transport 20 个降为 2 个、execution 19 个降为 6 个；这是目录导航的简化，不是运行时性能收益声明。

## 当前异步契约（2026-10-14）

执行与传输只保留一条完成路径：`Forward::start` 返回 `Result<ForwardFuture>`；
`ExecutionTransport::start_*` 必须返回持有物理操作的 Future，不再用 `Option` 表达
“回退到同步”。路由查询、DATA/结果/Work 发送、flush、关闭和 fence 均由 Future
推进。纯本地账本变更、注册快照和非阻塞取消提交保持直接调用。

`ResourceRelease::begin_release` 必须提供异步完成回执；Python 的
`RequestResourceCoordinator()` 不接受同步释放回调或 worker 数量。启动时绑定
原生 lifecycle，或绑定 shared dispatcher 的 async callbacks。资源 hold 使用
`release_async`，取消观察者不取消物理释放。删除了独立资源释放 pool，以及
execution 中只为同步传输回退而创建的 delivery pool。

取消超时使用 `utils/native_runtime/src/io/timer.rs` 的 `AlarmGroup`，复用共享
Tokio IO runtime；每个 coordinator 不再创建定时线程。关闭 owner 会解除待完成
alarm；超出时钟范围的 timeout 保持 pending，不提前超时。

同步 Python CPU/GPU iterator 仍由业务 worker 执行，不能据此在业务回调里执行
同步 MM IO。Batching 控制线程只负责收集、分发和处理完成消息；`InputLease`
直接持有释放 Future，由共享 native runtime 推进，控制线程不再 `block_on`。

输入所有权依次为 `Queued → Collected → Running → Releasing`；排队取消、拒绝
提交或停止可直接转入 `Releasing`。物理计数直到释放 Future 完成才递减，释放完成
消息唤醒控制线程；`close()` 同时等待 batch、输入账本和在途释放清空。运行中的
业务取消可提前通知调用方，但输入仍保留到计算和释放均完成。释放期间的取消
不能把结果变成成功，也不能提前解除物理 fence。释放失败与 panic 均作为失败结算。

PyO3 对 `RequestResourceHold` 直接 await 原生 `release_async`，不经 Python
回调或新增 dispatcher。自定义 Python lease 仅接受 `async release_async()`，
在现有业务 owner loop 上使用共享 `CallbackDispatcher`；SDK 只绑定和关闭端口。
不接受旧同步 `release()`，也不把同步 MM 调用包装到 Python worker。

`execution/engine/tests/transport_fixture.rs` 只编入测试，把阻塞故障门转换为
测试 Future；它不参与生产分发。旧 control-worker 排队断言已改为验证：worker
被占用时原生 fence 仍推进、重复取消不重发、物理回执完成前 owner 不释放。

不提供旧 `Forward::execute`、同步传输 trait 或同步资源回调的兼容分支。自定义
Rust 扩展需实现当前 Future 契约；模型集成覆盖与这些局部协议测试分别报告。

### Batching 关闭与拒绝准入

`close()` 是物理所有权边界：调用方取消时，使用共享 `join_owned` 等待原生
输入排空和 Python dispatcher 关闭，再传播取消。dispatcher 的 SDK 引用仅在
完成关闭后移除；重复 close 不访问已经退出的业务 loop。只停止 SDK 自建 loop，
外部传入的 loop 仍归调用方所有。

停止状态仅存于 Rust manager。Python 绑定提交关闭时立即关闭准入，SDK 不再
为已停止的 manager 创建业务 loop。lease 校验可能执行 Python，因此在该边界
返回后重新检查 stop。准入被拒绝时不接管输入，调用方仍负责释放 lease；已经
接纳的输入由 Rust 的物理排空流程负责，不能因观察者取消而提前释放。
