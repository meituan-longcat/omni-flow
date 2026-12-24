# Native runtime

共享原生运行时位于 `omni_flow/utils/native_runtime`，Rust 统一依赖
`omni-native-runtime`，Python 使用 `omni_flow.utils.native_runtime`。
原独立 Python/Rust bridge crate 和包已整合，不保留兼容入口。

所有依赖该共享 crate 的 Rust 构件默认由 `src/allocator.rs` 使用 tcmalloc CPU 堆，
包括 Control/Data/Compute、业务原生扩展、MM daemon 和独立 Rust benchmark client。
直接调用动态 `libtcmalloc_minimal` 的 `tc_*` API，不依赖 Python 的加载顺序或 `LD_PRELOAD`；
各扩展使用同一个系统动态库，禁止每个扩展静态嵌入独立 allocator。
构建和运行机器必须提供 gperftools（MTOS/RHEL：`gperftools-devel`；
Debian/Ubuntu：`libgoogle-perftools-dev`），缺少库时链接或启动失败，不静默退回 libc。
依赖通过 pkg-config 查找；隔离工具链需配置目标库的 `PKG_CONFIG_PATH`，不能指向其他架构。
部署 wheel 使用 native Linux tag 并关闭 auditwheel 私有库打包，运行环境须提供同一动态库；
它们不宣称无需系统依赖的 manylinux 可移植性。
CUDA 显存、MM Host/Device 资源池及其 IO fence 仍由原资源管理器管理；
Python/C/C++ 的非 Rust 分配也不在这个 Rust 默认值的保证范围内。

Linux 扩展必须在动态依赖顺序中将 `libstdc++` 放在 tcmalloc 前面。tcmalloc 同时导出
C++ new/delete；晚加载时不能让第三方 C++ 对象的分配、释放分别绑定到不同堆。
`build.rs` 统一控制链接顺序，allocator 中的 ELF 初始化条目仅保留 C++ ABI 符号地址，
防止纯 Rust cdylib 的依赖被 `--as-needed` 裁掉；它不执行分配或调用 C++，也不增加
每次分配的逻辑。Rust 仍直接使用共享 tcmalloc 的 `tc_*` API。
回归入口为 `data_flow/v2/tests/native_python/test_allocator_import_order.py`：
显式设置 `OMNI_FLOW_NATIVE_LIBRARY` 和 `RUSTC`，覆盖两种 import 顺序、已存在的
PyZMQ context，以及不含 C++ 业务代码的 Rust cdylib。测试子进程不使用 `LD_PRELOAD`。

公共 Rust 依赖统一在根 `Cargo.toml` 的 `[workspace.dependencies]` 声明版本与路径，
成员使用 `workspace = true`，各自保留 feature、optional 和默认 feature 契约。
不要把 PyO3 extension-module、Tokio IO、JSON 布局等能力直接加入公共依赖的默认 feature，
以免独立 daemon、纯 Rust 调用方和 Python 扩展互相污染。系统原生依赖的发现也由其共享
所有者处理：tcmalloc 由本 crate 的 build.rs/pkg-config 解析，不在各 example 复制探测或加载。

| 位置 | 职责 |
| --- | --- |
| `src/{task,promise,completion_port,io,process}.rs` | 原生任务、完成通知、IO 和进程边界 |
| `src/{service_abi,cuda_stream,subprocess}.rs` | 原生服务 ABI、CUDA stream 读取、进程通信 |
| `src/bindings/` | 可选 `python` feature：owned Future、GIL、业务回调、owner-loop、对象转换及 capsule 适配 |
| `src/bindings/adapters/` | 宿主显式注册的 FD、ZMQ、subprocess Python 适配 |
| Python 模块 | await、业务调用、hook 选择和关闭的薄适配 |

Control Flow 的 record/payload 转换留在 `control_flow` 的 Python 绑定中；
资源生命周期由 Data Flow 管理；启动 GC 配置位于 `utils/startup.py`。
共享模块不按模型身份选择路径，不另建 executor、完成通道或资源权威。

`task::submit_owned` 在现有 continuation workers 上推进原生 Future，适用于包含
CPU 元数据阶段、同时需要异步 IO fence 的任务；`submit_cpu` 复用同一所有权契约。
实际收发与 timer 仍使用 `io` 的原生异步适配，不把 CPU 批处理放到 IO readiness workers。
两类提交都由任务保留原资源，丢弃观察 Future 不撤销已接受的分配或跳过物理排空。
容量、准入和取消仍由调用方原有 owner 管理，没有新增调度器或资源账本。

无 `python` feature 时不依赖 PyO3。Python 适配与原生调用复用同一组类型，
Rust-only IO 无需经过 Python dispatcher。不同 cdylib 仍有独立静态运行时，
跨库仅通过版本化 ABI；已有 capsule 标识保持不变。
原生 service ABI、MM/RPC 和计算子进程的通用帧上限统一为 32 MiB，
由 Rust 的 `DEFAULT_MAX_FRAME_BYTES` 定义并导出给 Python 启动适配。
MM 部署默认使用同一容量；显式声明的更小帧预算仍然生效。
健康检查、取消和观察通知仍保留专用通道的 64 KiB 预算。
观察者取消、物理排空、owner-loop/context、固定业务线程、CUDA stream
和分阶段退出契约保持不变。同步计算隔离不用于包装 MM IO。

计算进程组的 `exchange_async` 在共享 `OrderedLane` 内原生等待容量，
不占 Python worker，也不因暂时满队列拒绝 workspace 准备或清理。
容量仍限制已接受的执行批次；等待者由调用方请求准入约束并持有各自参数。
所有 rank 保持相同批次顺序。关闭会唤醒尚未准入的等待者并拒绝其提交，
已准入的计算仍须物理排空。底层 `submit` 保留显式非阻塞拒绝语义，
需要等待的调用方使用 `submit_wait`；取消等待不得重放已经接受的计算。
原生等待 Future 丢弃可取消未准入任务；Python 观察者取消不丢弃 owned operation。
容量等待者不承诺 FIFO，调用方需自行保证同一请求的依赖顺序。

已有 generator 资源程序及历史同步 hook 配对仍属于业务接口迁移项，
不代表全仓 async-only 已完成。历史设计、迁移账本与历史测试证据保存在
[docs](docs/MIGRATION_HISTORY.md)，不能作为本次整合的模型 CI 或性能证据。

词法边界审计入口为 `scripts/audit_boundaries.py`；审计结果不能替代取消、
重入、跨扩展所有权及集成测试。Python feature 和无 Python feature 均需验证。

## 2026-10-14 整合验证

- workspace 全 feature、全 target 编译通过；无 Python feature 编译通过。
  Data Flow core 的独立依赖树不含 PyO3。
- 共享运行时 98 passed / 5 ignored；真实 Redis service_process
  69 passed / 1 ignored（4 个测试线程，配置超时与断言未修改）。
- Python Future、hook、资源程序、FD、ZMQ、subprocess 和关闭回归：93 passed。
  真实 MM async：12 passed；prefix/callback：13 passed / 1 skipped；
  进程退出与资源回收：3 passed；构建脚本：12 passed。
- JSON 指纹断言在默认与 `serde_json/preserve_order` 下均通过。
  `ServiceConfig` fixture 经真实配置反序列化获取可选字段默认值，
  同时适用于尚未合入的 `host_capacity` 字段，不再遗漏结构体字段。

最初服务测试默认并发时有 3 项 Redis 连接超过 100 ms；4 并发复验通过。
最初将独立 native 集成脚本直接交给 pytest 时缺少 daemon/library 初始化；
使用脚本要求的参数重新运行通过。未执行模型/GPU CI，也没有性能收益结论。

### Retained continuation projections (work in progress)

`NativeAsyncLoop.submit_retained(key, payload, coroutine)` retains the original
compute projection alongside its original `NativeLoopCall`. Registration and
`cleanup_retained(key, coroutine, claimed)` must run on that loop, before their
coroutine bodies can advance. `key` is an existing protocol's unique activation
identity (including its generation), not a reusable request/session name or MM
release authority. A domain adapter must validate that identity and all native
capabilities itself.

`retained_preparation(key)` returns the same preparation receipt; await it before
reading/mutating partially prepared data. `claim_retained(key)` requires a
successful preparation and permits one compute admission. `retained_payload(key)`
is a borrowed projection for cleanup, not another admission. Cleanup requires the
expected claimed/unclaimed phase and a completed preparation (which may have
failed). Repeated cleanup submission closes the unused coroutine and returns the
original cleanup receipt. `release_retained(key)` removes the projection only
after that exact cleanup callback succeeds. Payload destruction occurs outside
the registry lock; failed/unconfirmed cleanup prevents owner shutdown.

These are callback ownership/fanout contracts. They do **not** certify MM IO:
the domain cleanup must await every original native physical fence, preserve
partial allocations, clear completed failure frames where needed, and retain
views until safe. No MM lifecycle authority, executor or event loop is added.
The SGLang scheduler stage adapters and Engine preflight/terminal aggregation
consume these interfaces. Actual MM/PP model validation and retraction resource
handling remain incomplete; these component tests are not production PP evidence.

`retained_claimed(key)` observes the original native admission phase.
`wait_retained_cleanup_async` awaits registration of the original cleanup receipt
using the shared native Promise/CompletionPort, including when terminal arrival
precedes cleanup submission. Await the returned `NativeLoopCall.wait_async` for
the callback's actual completion. Observer cancellation does not cancel another
observer or the eventual cleanup. Unknown submission resolves waiters with an
error, not an empty success; the projection remains retained.

### Native business execution domains

Control Flow binds Rust forwards to its existing `WorkerPool`. A role may set
`interface_workers: {parse_request: 8, generate: 8}` for its actual interface
names. Each engine reuses one pool per configured interface across nodes and
activations; unconfigured interfaces share that engine's original forward pool.
This is a per-engine setting, not a process-wide thread limit. Counts must be
positive integers and are immutable after bindings are sealed. Explicit counts
for Python forwards are rejected rather than silently ignored.

`submit_owned` and `submit_cpu` are system operations and do not inherit business
execution. Use `submit_business_cpu` for blocking business computation and
`submit_in_domain` for an owned business continuation. A framework adapter may
retain the capability while polling nonblocking orchestration on system workers;
its explicit business computation still uses the interface pool. Without a bound
execution domain, standalone calls use the shared runtime and do not establish
business isolation.

Native business services use `call_in_domain`, whose retained, versioned C ABI
preserves the dispatch capability across libraries without passing Rust trait
objects. Providers decide whether their Future polls are nonblocking; the default
isolates them. Native forward's detached owner must preserve this domain too.
MM calls, graph-control owners and cancellation signals stay independent of the
business queue. ACK, observer cancellation and physical join remain mandatory;
thread isolation does not grant permission to retire outstanding resources.

### Owned close participants

`bindings::close_participant` separates coordinator ordering from resource
ownership. `RoleShutdown.register_close_participant(capsule)` claims one owner
for one coordinator. Its returned registration is scoped to that Role;
`admit_close_participant(registration, source, value)` keeps the original Role
admission guard through the provider's synchronous ledger update. The provider
validates its original ledger. This call must not perform IO or computation.

At close-plan capture the coordinator supplies versioned capabilities for its
existing dispatcher, owner loop and weak callback identity. Quiesce seals
resource admission; drain returns the actual physical receipt through the
existing ServiceV2/owned Future machinery. A failed receipt retains ownership
and can be retried. An observer disappearing never proves physical completion.
`dispatch_abi` observes existing Tasks without creating a new event loop or
forwarding observer cancellation to those Tasks. Numerical callback contexts
retain only weak per-invocation stage metadata; an expired child context cannot
become live again on a later close attempt.

Compute Flow's `NativeComputeClose` owns the original numerical executors,
original Task ledger, configured device fence and bound cleanup callback.
It joins host work and Tasks, fences the device, then clears graph/model state.
The coordinator still waits for engine/batch predecessors and retires MM only
after successful participant drain. CF contains no executor, encoder or device
cleanup implementation. Existing audio and vision encoder roles use this
contract; this does not migrate other examples' business APIs.

The original ThreadPoolExecutor queue/join is still Python runtime machinery.
This bounded compute bridge declares `MODEL_COMPUTE | PYTHON_RUNTIME`, not
`NATIVE`. The participant protocol explicitly admits that contract while strict
native MM/transport/physical-close bindings remain unchanged. All resource
ordering, receipts and admission ownership stay Rust-owned. No MM IO is placed
on these numerical workers. SDK and CF must both be rebuilt when introducing
this versioned protocol; old encoder-specific registration APIs are removed.

Successful compute drain also retires its dispatcher/loop adaptation metadata
under the provider extension's GIL. Each cdylib has a separate PyO3 deferred
reference pool; acquiring GIL in the coordinator cannot flush the provider's
pending decrefs. The receipt follows this retirement. Failed drains keep their
original metadata for retry. The resource owner's completed receipt remains
idempotent after successful metadata retirement.
