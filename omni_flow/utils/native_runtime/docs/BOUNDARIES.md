# Rust/Python 边界收敛清单（2026-10-07）

> 本文件保留首轮审计及当时的迁移分类，不表示当前尚未实现。
> 当前代码边界及保留理由见 [REVIEW.md](REVIEW.md)，执行状态见
> [MIGRATION_PLAN.md](MIGRATION_PLAN.md)，实际验收见 [VALIDATION.md](VALIDATION.md)。

初始审计基线：`1283ef85af993ca78668c83e51206a3dc0aec590`。
词法扫描脚本 `scripts/audit_boundaries.py` 只辅助定位，匹配次数不是实际跨语言调用次数。

## 1. 系统机制：移除 Python 中转，不纳入必要业务桥接

下列路径按默认实现分类。用户覆写的同名接口必须显式保留业务回调契约，不能按函数名绕过。

| 路径及代码位置（仓库相对路径） | 可转为 Rust→Rust 的部分 | 必须保留 / 迁移约束 |
|---|---|---|
| 图结果：`omni_flow/control_flow/sdk/execution.py::_publish_result`；`src/bindings/execution/python_execution_context.rs::publish_result`；`src/execution/engine/completion.rs::send_result_exact` | 原生 Envelope 创建、路由、发送、重试判定、发送回执直接连接原生 context/transport；删除 `sdk_call(native method)` 和中间 Python event 编解码 | Python 用户输出首次转入 native、最终 Python 消费者取结果仍是必要边界；不能删实际发送确认 |
| 准入/取消查询：`sdk/execution.py::admit_activation`；`src/execution/engine.rs::admit_activation`；`src/roles/hooks.rs::ActiveCancelInterfaces` | 默认取消状态、注册表查询、TTL/失效、准入检查由原生 owner 完成，不能通过 Python worker 再进 Rust | 自定义 cancel policy 需要业务桥接；取消传播、tombstone 和远端查询语义保留；已有缓存候选不能当全量迁移 |
| 资源取消 hook：`sdk/role.py::_cancel_resource_waiters/_cancel_request_local`；`src/python_execution.rs::set_resource_callbacks` | 原生 active interfaces 标记、原生 capacity waiter wake、MM `cancel_named_request` 可以直接调用；删 Python callback → Future.result → Rust 的往返 | 对当前 MM 默认实现成立；自定义 MM adapter/hook 仍需桥接。跨 CF/DF 扩展不能直接共享裸 Rust Arc，需共享 crate 内组合或版本化句柄 |
| 资源 quarantine：`sdk/role.py::_quarantine_request_resources` | 默认实现仅 `_resources.quarantine(request, reason)`，应安装原生资源回调 | 保持同一资源权威和 quarantine 证据；用户 override 单独桥接 |
| 内建 transport hook：`sdk/execution.py` 的 memory_hook / HandlerSet；`src/python_execution.rs` 的 hook selection | native InMemory/网络 transport、内建 handler 直接调用；初始化时声明适配能力，避免热路径反复 Python introspection | 当前已提取 `_native` 的 transport 已直连，不能重复记作待优化往返；真正覆写的 Python transport 仍保留 |
| 远端启动/退役：`sdk/execution.py::attach_remote_graph_call/_retire_remote_idle`；`src/execution/remote_retirement.rs` | 原生 context 初始化、route cleanup、idle release、lease/work retirement 直接挂原生事务 | 用户 setup/finalizer 保留；remote-idle 不等于 IO 已排空 |
| 序列发布：`omni_flow/data_flow/client/sequence/publication.py::PublicationQueue`；`client/protocol/sequence.py::_settle` | per-writer 提交顺序、队列、失败传播、pending receipts、最终 ACK 校验放回 Rust sequence owner；移除 Python 发布线程池 | Python 只提交真实 compute 产物/张量描述一次；源缓冲保留至实际完成，不等待凑批，不省略终态校验 |
| forward 元数据：`client/forward/llm.py::finish_native_forward/accept_native_forward` | producer 分组、op ID/proof 路由、pending publication 跟踪和本地 native→JSON→Python→native 传递改原生事务/句柄 | CUDA 当前 stream、PyTorch tensor、forward 输出事实来自 Python，需边界适配；跨进程序列化仍存在 |
| MM RPC：`data_flow/v2/client/rust/rpc.rs` | 所有 MM wire method 共用原生 async IO，Rust 调用者直接 await；与 Python bridge 分开核算 | 本候选已改底层 transport；高层同步 SDK 尚在 `block_on`，没有全部异步化；owner 握手仍为启动期同步 |
| 完成回执：`v2/client/native/sequence/{sequence,kv_sequence}.rs`；`native/control/client.rs::OperationFuture` | 回执查询、验证、ACK、retirement 由原生 Future/state machine 接续，不经 Python `.done/.result` 轮询 | socket 响应到达不等于 MM operation 完成；MM 原子订阅+状态快照通知协议尚待实施 |
| close/finalizer：`sdk/execution.py::_finalizer/_idle_callback`，Data Flow 的 `close_resources` / lease close | 框架自带资源释放、route 清理、native subscription 退订和 physical drain 使用原生 future/finalizer | 用户 `finally/close/aclose` 必须执行；shutdown 先停准入，再排空真实操作，最后解绑 loop |
| native Drop：`v2/client/native/control/grant.rs::GrantOwner`；`resources/tensor.rs::ViewLease` | 这些 Drop 的资源机制已在 Rust，无需新增 Python 桥接 | Py 对象最后引用、DLPack capsule/PyTorch deleter 另行审计；不能把所有析构都称为可无 GIL |

这些迁移属于 Control/Data Flow 的领域状态机。通用 bridge 不拥有 request、lease、MM
allocator、缓存、发布或取消的第二套状态。当前 `native::io` 是 Python-free 基础模块，
其目录在共享组件内不意味着 Rust→Rust IO 属于跨语言交互。

## 2. 必要 Python 边界：统一接口，保留真实业务语义

- `role.interface` 用户普通函数、同步 generator 的创建/next/close：有界业务 executor。
  Python 字节码仍需要 GIL；worker 仅承载用户同步代码，不能包住 native IO 等待。
- async interface / async generator：绑定原始 interpreter/loop/contextvars；loop 创建并推进
  coroutine，Rust 提交后挂起；不能让 native worker `.result()` 等同一 loop。
- 输入/输出 Python 对象、PyTorch/DLPack、用户 prefix selection：只在边界转换一次；持有
  原生 lease/pin 和真实 CUDA fence。prefix match/allocate/publish 状态机不留在 Python。
- 用户取消策略、用户 transport override、资源 hook、finalizer：显式注册能力和执行模式；
  默认系统实现使用 native callback，真正用户回调才走相同 dispatcher。
- Python 消费者的结果与异常：一个 awaitable/完成通道；保留异常、取消和 contextvars。
  无 Python 消费者的 native continuation 不创建 Python Future。

统一抽象沿用现有组件，而非另造一套：native Promise/Task → CompletionPort → loop adapter；
业务调用沿用 business dispatcher。IO readiness、业务执行、Python 结果交付分别调度。
统一契约不等于将所有路径强制塞到同一条队列。

## 3. 本轮已收敛的候选与未完成部分

已实施于本隔离候选：

1. `native/src/io{,/framed}.rs`：Tokio readiness、异步连接准入、分帧、控制/数据独立容量；
   收到并校验回执后才复用连接，不自动重发不确定 mutation，关闭唤醒排队者。
2. `RpcClient::call_async`：所有 MM wire method 共用上述 transport。同步 `call` 仅兼容包装。
3. 复用先前 CompletionPort 原型和测试：native 生产线程只入队并通知 Unix FD；Python
   对象转换在 owner loop drain，完成槽在提交前预留。没有重新发明第二套完成队列。
4. `bound_owned_future_to_python`：复用相同 future driver，观察者取消不丢弃 native
   completion/bookkeeping；首次推进排入 native task，不在 Python 调用栈执行 MM JSON 工作。
5. `Client.call_json_async` / manager `request_async` 连接同一端口；Data Flow 扩展注册同一
   bridge 类型。没有强行将尚未验证的 Control Flow 默认发送路径切到端口。

当前状态以 MIGRATION_PLAN.md 的账本和 stage 记录为准。生产 KV/publication Python
executor 已删除，MM operation 通知协议、observer O(1) 退役和 64 项 drain 预算已实现。
但 prefix C32 仍退化；CF 初始化、PublicTransport SDK driver、DF 所有权索引/manager stop
及全量析构审计尚未完成。不能把这些未完成项归为用户业务而跳过。历史同步 API 仅在
其确为同步调用契约时保留，异步生产调用方必须完成替换。

## 4. 实现方案调研与取舍

- PyO3 detach：释放 GIL，不能释放同步调用所在的 asyncio 线程。对已有同步兼容入口有用，
  不能作为 IO async 的替代。见 [PyO3 parallelism](https://pyo3.rs/main/parallelism)。
- pyo3-async-runtimes：可参考 TaskLocals、loop/contextvars、Future 适配；其取消 Rust future
  的契约不能原样用于已提交 MM mutation，需保留独立操作 owner。暂不为换库新增第二套
  driver。见 [future_into_py](https://docs.rs/pyo3-async-runtimes/latest/pyo3_async_runtimes/generic/fn.future_into_py.html)。
- FD 完成通知：当前复用 nonblocking Unix socketpair，只有空→非空通知，不人为延时凑批。
  Linux eventfd 可作为相同协议的后端，但没有证据说明换 FD 即有收益。通知与结果状态
  分开保存；丢 observer 不丢操作完成。见 [eventfd](https://man7.org/linux/man-pages/man2/eventfd.2.html)。
- loop.add_reader + owner-loop drain：将 GIL 需求限制在消费侧，不能消除 Python callback
  排队。loop 支持能力在绑定时检查，不支持时明确失败；不默默退回 Python IO worker。
  见 [asyncio event loop](https://docs.python.org/3/library/asyncio-eventloop.html#watching-file-descriptors)。
- free-threaded Python：不是本轮直接替换项；Python/PyTorch/扩展兼容和共享状态同步需要
  独立验证。也不能修复 loop 被同步 IO 阻塞、串行队列和多余往返。

## 5. 验证与收益口径

当前 shared bridge 测试：24 passed、4 ignored（显式实验）；Data Flow RPC 合约前轮
11 passed、1 ignored；Data Flow PyO3 扩展 cargo check 通过。新增 owned port 测试在
Python 持 GIL 且取消 observer/关闭 port 后确认 native 工作仍完成。

这些不是模型 CI 非退化证明。C32 microbenchmark、相关集成 CI、DeepSeek/Qwen3 Omni
模型 CI、长稳仍应分别登记。先验证必要/实际跨语言次数、native-ready→queued→loop-drain
→convert→resume 的分布，再测试关闭采集的端到端结果。历史探针有慢调用采样偏差，
不能把历史 GIL 重新附着占比直接换算成本候选 TTFT 收益。当前不满足提交/push门槛。

本轮复验：CF 和 DF 两个 PyO3 宿主编译检查通过；共享契约 24 passed / 4 ignored，
MM RPC 合约 11 passed / 1 ignored。owner-loop drain 已避免第二次 threadsafe 唤醒。
C32 完成通知微基准（debug，asyncio，同进程交错三轮，每种方案 600 批 / 19200 次完成）
每批平均 879.48 → 659.75 µs，p99 1086.30 → 678.12 µs。
这是整个 port 路径对 direct 路径的比较，不能单独归因于最后一处 call_soon 修改，
也不代表 MM / 模型 E2E 收益。原始记录：`/tmp/omni-rust-perf-20261004/artifacts/unified-port-c32-final.log`。
