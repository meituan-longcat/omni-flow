# Python 代码的职责与保留依据

Control Flow 的运行时所有权在 Rust。Python 文件仍然有调用方，不能把文件后缀当作删除依据；PyO3 内调用 Python 也不能算作消除了语言边界。

## 按功能查找

| SDK 文件 | 保留功能 | 主要调用方 / 验证 |
| --- | --- | --- |
| `graph.py` | 执行 Python 图声明、捕获源码和业务对象，调用原生编译器；不实现第二套拓扑算法 | examples 的 graph、部署；graph compiler / graph values 测试 |
| `protocol.py` | Python 枚举、原生值类型导出、参数适配 | SDK transport / execution、protocol parity |
| `execution.py` | Python forward/迭代器、opaque value、事件循环与原生 graph handle 的适配 | Role、直接 engine SDK 用户；execution / forward / callback 测试 |
| `role.py` | Python 业务覆写发现、一次性启动配置、shared bridge 绑定 | Compute Flow / examples 的 RoleImpl；Role process / graph origin / shutdown |
| `role_lifecycle.py` | 实际取消方法签名绑定、环境配置读取、启动探测 | Role；hook identity / lease / startup |
| `role_results.py` | 原生结果转为 Python 对象；保留迭代 ACK、关闭与析构释放语义 | Python graph-call 消费者；native graph origin / resources |
| `role_transport.py` | MM 元数据、Python decoder 和真实 inbound materialization 边界 | Role 输入；payload native inputs / real MM |
| `resources.py` | 用户异步 scope 与原生 lease/subscriber 生命周期适配 | Role、生命周期扩展；resources / subscribers / lease |
| `batching.py` | Python 业务帧与迭代器适配，使用原生 batching owner | Role batching；batching / sync-forward-context |
| `payload.py` | Python 对象与原生 event/action 的必要转换 | execution / transport；payload / action bindings |
| `transport.py`、`transport_memory.py`、`transport_zmq.py` | SDK 传输扩展、Python handler、测试故障注入和 legacy server API 适配；传输/ACK 状态由 Rust 负责 | Role / direct SDK / transport 故障测试 |
| `http_context.py` | 自定义 Python HTTP handler 的 ContextVar | `utils/http_server.py`、Role；native HTTP |
| `timeline.py`、`timeline_collector.py`、`timeline_analyze.py` | 原生时间线的 Python scope、HTTP 控制和命令行分析 | Compute / HTTP / timeline CLI |
| `compute_observability.py`、`profiler.py` | Python compute 上下文与 profiler 业务回调 | Compute Flow、性能观测与 profile 控制 |

SDK 保留现有公开模块路径。没有为了目录分组给每个 Python 模块再增加一层转导出文件。原生功能的目录导航见 [架构](architecture.md)。

## 本轮删除与合并

- 删除 `sdk/callbacks.py`：只是 shared runtime 两个函数的转导出。所有现存生产、example 和测试调用方分别直接导入 `utils.native_runtime.callbacks.close_async_iterator` 和 `utils.native_runtime.hook_adapters.is_default_hook`。
- 删除 `GraphParser._get_reachability_cache`、`_get_node_map` 和 `_lb_info_needs_seq_ordering`：没有调用方；保留真实使用的原生 graph query 和公开 reachability 接口。
- 删除 `payload._decode_materialized_wire_event`、`MaterializationBoundary._localize_inbound_media`：没有调用方；实际接收路径使用原生 materialization carrier 的 `decode_materialized` 和 `_copy_inbound_tensor_meta`。
- 删除 `GraphCallContext._send_result_exact`：没有 Python 调用方；真实结果发布和发送 ACK 仍由原生 context/transport 处理，实际发送改由必选的原生 Future 契约承担。
- 删除 `RoleImpl._await_lease_finish`、`_call_cancel_registry`、`_end_graph_admission`：没有调用方；保留实际 lease Future、取消 coordinator 和 shutdown/admission owner。
- 删除 Rust `bindings/python_sdk.rs`：只转导出 shared business register，扩展初始化直接调用同一共享注册函数。
- 合并五个 Entry 协议转导出文件到 `roles/entry/mod.rs`；`roles::http_*` / `roles::openai` 的公开 Rust 路径保持有效。
- 删除 `support/promise.rs`：直接从 shared runtime re-export 同一个 promise 模块，所有权与类型未变。

这些私有函数的删除依据是全仓 Python/Rust 引用、字符串动态查找、导出列表和装饰器注册的联合检查，再运行行为回归。不能仅凭文本引用次数判断死代码。

## 特别保留的动态入口

`@async_implementation(...)` 注册的 `_before_terminal_resources_async`、`_finalize_request_resources_async`、`_stop_infrastructure_async` 等由共享桥接解析，不能因名字只出现一次便删除。

`transport_zmq._schedule_action` 从 Rust `python_public_transport` 通过 `getattr` 调用。同步 generator 的创建和迭代仍必须遵守共享业务 worker 和 CUDA/取消物理完成契约。

`GraphCallResult.__del__` 补充 PyO3 循环 GC 的最终释放边界；`http_context.current_http_exchange` 为真实 Python HTTP 覆写保存上下文。这些也不是闲置工具。

## 尚未完成的迁移

`role.py`、`execution.py`、`transport_zmq.py` 仍包含较多 Python 业务适配和启动胶水；此次清理没有把它们宣称为全量 Rust 化。进一步迁移必须覆盖实际业务覆写、实例替换、异步迭代、callback 重入和取消后的物理 drain。请求期 MM IO 必须使用 Rust 原生 Future，不能用 Python worker 包同步 IO。

低层 Rust 扩展现统一使用 Future 契约；保留同步业务计算适配不代表允许同步 MM。模型端到端 CI 和性能结果独立于本地 SDK 回归。


## 本轮验证（2026-10-14）

第二波提交 `9d80c706` 后的目录整理和异步接口迁移，已在第三波 `e17721c5` 推送；推送后 pull 确认同步。下列 442/501 结果仅对应早期目录整理快照。

- 两个 Rust crate 完整默认测试：442 passed、0 failed、2 ignored；忽略项为显式 allocation/timing 测量。
- 新构建的 Python 扩展：501 passed，无 skip，188.54 秒；包含删除守卫和真实 Redis/Role/MM 边界。已有 example 正则转义警告不影响测试结果。
- `cargo check -p omni-flow-control-core --features python --tests`、Python 修改文件语法检查和完整 diff 空白检查通过。
- 首次编译暴露一个随文件搬迁失效的 fixture 相对路径，已修正。首次 pytest 因隔离工作树未提供仓库自带 SGLang 而无法启动，接入同一子模块源码后完整重跑通过。
- 日志和文件指纹保存在工作区 `artifacts/control-flow-organization-20261014/`。最终目录声明顺序整理后另行通过 Python feature 的测试编译。

本地单元回归不能替代历史兼容全集、模型端到端 CI、性能 A/B 或 Clippy；验证边界详见 [`../tests/README.md`](../tests/README.md)。

### 后续异步清理

移除 Python RequestResourceCoordinator 的同步回调构造参数和 hold.release，
更新实际调用方为原生 lifecycle / async callback / release_async。释放业务覆写
必须是 coroutine 或显式配对的 async 实现，不再通过 `_call_forward` 包装同步
释放。删除 PythonForward 内不可达的旧 emitter 阻塞消费分支、传输同步等待
辅助函数及独立释放/传输回退线程池。保留当前测试使用的不可变协议输入，不再
为历史接口补兼容分支；诊断 helper 要求 Role 正常初始化。

以上早期 442/501 计数只对应目录整理阶段；最终验证和空图数据以本次性能报告
为准，不能用早期结果证明后续异步接口修改。

补删仅用于旧上下文管理器接口的 `RequestCountLimitLock` 和
`_acquire_request_cache_limit_lock`。当前调用直接持有 native request limiter 的
lease；测试继续验证显式 lease 与 graph-call admission 共用会话额度。
此删除不改变 limiter 或准入算法，不保留历史调用桥接。

最终接口迁移、验证和逐启动数据见
[单接口 1～128 报告](../../../.agents/skills/omni-flow-performance-optimization/references/findings.md)。


### 第三波推送后的 batching 释放修复

`InputLease` 改为原生 Future，移除 `python_batching.rs` 中的 `block_on` 以及
动态调用同步 `release()` 的分支。默认 native hold 无新增 Python 回调；只有
显式自定义 Python lease 使用共享 dispatcher 执行 `async release_async()`。
SDK 在 native manager 物理排空后关闭 dispatcher，再结束自建业务 loop。

输入对象在释放完成前保持可达；公开取消、排队拒绝、停止和释放异常都经过同一
Rust 所有权账本。详情与验证入口见 [`../tests/README.md`](../tests/README.md)。

关闭适配继续复用 shared `join_owned`：取消 close 观察者不跳过 dispatcher
收尾，重复 close 不访问已关闭 loop。准入检查读取 Rust 停止状态，不另建 Python
状态机；校验阶段重入 stop 时拒绝转移 lease 所有权。详见审查记录中的关闭边界
复审。模型集成结果不由这些 SDK 测试代替。
