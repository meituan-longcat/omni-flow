# Rust ZMQ Server 迁移设计

## 1. 背景与目标

`omni_flow/utils/zmq_server.py` 当前承担所有 Role 与 MemoryManager 的跨进程 RPC：

- 跨机 TCP：`ROUTER/DEALER` + JSON；
- 同机 IPC：`ROUTER/DEALER` + MessagePack；
- 基于 `__path__` 的路由与 Python `async` handler 调度；
- 同机 IPC 的连接池、超时隔离、过载保护与安全关闭。

现有 Python 实现包含多个线程、两个 asyncio loop、`ThreadPoolExecutor` 与 `inproc` reply bridge。高并发同机调用下，Python socket 操作、线程切换和序列化会引入额外开销。

目标是在**不改变现有业务调用接口、服务发现格式和 wire protocol**的前提下，将 ZMQ I/O、poll、socket 生命周期和连接管理逐步迁移到 Rust，优先优化同机 IPC 路径。

非目标：本设计不把现有同步 RPC 改造成 fire-and-forget 消息系统，也不修改 Graph/MemoryManager 的业务协议。

## 2. 调研结论

### 2.1 mstar Rust 模块

mstar 的 `rust/src/communicator.rs` 实现了 `RawZmqCommunicator` 和 `ZmqCommunicator<M, C>`：

- 通信模型为每实体一个 `PULL` inbox、每 peer 一个懒创建的 `PUSH` socket；
- 支持 `ipc://` 与 `tcp://` endpoint；
- 发送端缓存 peer socket，并依赖 libzmq 自动重连；
- 消息本体是 opaque bytes；默认 codec 为 MessagePack；
- 可通过 `eventfd` 与 ZMQ socket 一起 poll，实现计算完成时立即唤醒；
- 通过 PyO3 向 Python 暴露 bytes 收发接口；构建方式为 `maturin`。

该模块可复用的工程实践：

1. Rust 持有 ZMQ context/socket；
2. socket 单线程/单所有者使用；
3. 连接按 peer 缓存；
4. 传输与 codec 分层；
5. 阻塞收发释放 GIL；
6. `linger=0` 和 IPC stale socket 清理。

### 2.2 不可直接替换的原因

mstar 是单向 `PUSH/PULL` mailbox，而 omni-flow 当前是 request/reply RPC：

| 对比项 | mstar | omni-flow |
| --- | --- | --- |
| Socket pattern | PUSH/PULL | ROUTER/DEALER |
| 调用语义 | fire-and-forget | 请求等待 handler 响应 |
| 路由 | peer id / endpoint | `__path__` + handler |
| 响应关联 | 无 | 同一 DEALER 请求响应 |
| 服务端 handler | 不涉及 | Python async handler + 指定 asyncio loop |
| 编码 | opaque bytes / MessagePack | TCP JSON，IPC MessagePack |

直接把 `ZmqTransport` 改成 PUSH/PULL 会丢失远端 handler 的受理结果、错误传播与 MemoryManager RPC 语义。若在 PUSH/PULL 之上补 request id、reply inbox、pending map、timeout 清理，最终会重新实现一套 RPC；因此不采用该路径。

## 3. 兼容性约束

第一阶段必须保持以下契约不变：

| 项目 | 当前契约 | Rust 实现要求 |
| --- | --- | --- |
| Python 接口 | `register_route/start/stop/send_request` | 保持不变 |
| TCP 编码 | JSON | 保持 JSON |
| IPC 编码 | MessagePack | 保持 MessagePack |
| 请求 envelope | `{"__path__": path, "data": payload, "__ts__": timestamp}` | 字段与含义不变 |
| 响应 | Python handler 返回的 dict | 保持不变 |
| ROUTER 帧 | `[identity, b"", payload]` | 保持不变 |
| 服务发现 | `ip`、`port`、`ipc_path` | 保持不变 |
| 本地路由 | 有 `ipc_path` 且目标为 local host 时走 IPC | 保持不变 |
| 超时行为 | IPC 超时后废弃 DEALER | 保持不变 |

这使 `RoleImpl`、`ZmqTransport`、`MemoryManagerClient`、ServiceRegistry 以及现有跨进程 Graph/MemoryManager 流程无需修改。

## 4. 目标架构

在 `omni_flow/rust/omni-flow-zmq/` 新建独立 maturin package，参考 mstar 的 crate 配置和 PyO3 暴露方式：

```text
omni_flow/rust/omni-flow-zmq/
├── Cargo.toml
├── pyproject.toml
└── src/
    ├── lib.rs       # PyO3 surface
    ├── rpc.rs       # ROUTER/DEALER request-reply transport
    ├── codec.rs     # JSON / MessagePack codec
    └── lifecycle.rs # endpoint、socket 与关闭管理
```

核心对象：

```text
RustRpcServer
├── tcp_router: ROUTER（Phase 3）
├── ipc_router: ROUTER（Phase 2）
├── request channel
├── reply channel
├── receiver/ROUTER owner thread
└── start / stop / bound endpoint

RustRpcClient
├── TCP：每请求临时 DEALER（Phase 3）
├── IPC：worker-local DEALER pool（Phase 1）
├── timeout / decode error 时废弃 IPC DEALER
└── JSON / MessagePack encode-decode

Python ZmqServer facade
├── 保留 routes: path -> async handler
├── 保留 run_in_worker 的 loop 选择逻辑
├── 保留 public API 与错误包装
└── 将 socket I/O 委托给 Rust 扩展
```

### 4.1 Python async handler 回调模型

Rust 仅负责网络 I/O 和消息生命周期，不能在 socket 所在线程直接执行 Python async handler。正确执行链路为：

```text
Rust ROUTER owner thread recv
  -> decode path/data/timestamp + identity
  -> 经 PyO3 通知 Python facade
  -> Python 选择 IO loop 或 worker loop
  -> loop.call_soon_threadsafe 创建/调度 coroutine
  -> handler 完成后，将 result/error 写入 Rust reply channel
  -> Rust ROUTER owner thread 从 reply channel 取回响应
  -> 同一 ROUTER owner thread send_multipart(identity, b"", payload)
```

约束：

- 同一个 ROUTER socket 的 `recv` 和 `send` 必须在同一个 Rust owner thread；
- Rust 不得在持有 GIL 时执行 poll、socket I/O 或等待 handler；
- Python handler 的运行 loop 与现有 `run_in_worker=True` 语义保持一致；
- handler 异常、route not found、解码失败须编码为当前相同的 error response。

该模型等价于当前 Python IPC server 的 `inproc` reply bridge，但用 Rust channel 管理 reply，避免 worker 线程触碰 ROUTER socket。

## 5. 分阶段迁移

### Phase 0：兼容基线与压测

迁移前补齐/固化黑盒测试：

1. TCP JSON 与 IPC MessagePack round-trip；
2. `/_omni_flow_` 真实 `FrameMessage` 跨进程收发；
3. MemoryManager `/request` RPC；
4. malformed JSON/MessagePack、route not found、handler exception；
5. `return_error=True` 与 timeout 行为；
6. timeout 后迟到响应不能污染后续请求；
7. overload 拒绝、启动/停止/重启、随机 TCP 端口、IPC 文件清理；
8. 同机 IPC、跨机 TCP、多 Role 服务发现；
9. 单测、端到端压测分别记录 QPS、p50/p99、TTFT、CPU、上下文切换、RSS。

现有 `test_ipc_dealer_pool.py` 已覆盖 IPC DEALER 复用、超时废弃、迟到响应隔离及 stop 清理，应作为迁移回归用例保留。

### Phase 1：Rust IPC Client

范围最小、回归风险最低：

- 保留 Python `ZmqServer` server；
- 将 IPC DEALER 创建/复用、MessagePack 编解码、poll 和 timeout 后 socket discard 迁入 Rust；
- Python 保留 `send_request()`、本地 IPC/TCP 选择、async 包装和错误格式；
- TCP 路径不改；
- 通过 feature flag 选择 Python/Rust IPC client。

验收：所有 IPC client 单测原样通过；压测中不出现 response mismatch 或 socket 泄漏；观测到目标负载下 TTFT/p99 或 CPU 有明确收益。

### Phase 1 实现状态

已完成第一阶段的最小可灰度实现：

- 新增 `omni_flow/rust/omni-flow-zmq` maturin/PyO3 扩展；
- `ipc_rpc(ipc_path, payload, timeout_ms)` 在 Rust 中按调用线程和 IPC endpoint 缓存 DEALER；线程局部状态同时持有 ZMQ `Context`，且字段声明顺序保证 DEALER 先于 Context 销毁，避免 `zmq_ctx_term` 等待仍存活的 socket；
- Rust 在 `poll`、发送、接收或超时时废弃 DEALER；Python 侧 MessagePack 解码失败时调用 `discard_thread_local_dealer(ipc_path)` 显式废弃同一线程的连接，避免迟到响应或异常帧污染后续 RPC；
- `ZmqServer` 默认仍使用 pyzmq；设置 `__OMNI_FLOW_USE_RUST_ZMQ_IPC_CLIENT__=1` 且扩展可导入时启用 Rust IPC client；扩展缺失时自动告警并回退；
- 安装时设置 `OMNI_FLOW_BUILD_RUST_ZMQ=1` 可显式构建扩展，默认安装路径不引入 Rust 工具链依赖；
- 新增 `test_zmq_server_protocol.py`，直接以原始 DEALER 覆盖 TCP JSON、IPC MessagePack、空 delimiter、未知路由和 handler 异常的协议兼容性。

当前开发环境缺少 `rustc`/`cargo` 与 `pyzmq`，因此仅完成 Python 和 shell 静态校验（`py_compile`、`bash -n`、`git diff --check`）；Rust 编译和 ZMQ 运行测试需在具备这些依赖的环境执行。

启用示例：

```bash
OMNI_FLOW_BUILD_RUST_ZMQ=1 ./install.sh
export __OMNI_FLOW_USE_RUST_ZMQ_IPC_CLIENT__=1
```

在 Rust/扩展依赖未就绪的环境中，保持该环境变量未设置即可继续使用原 Python IPC client。

### Phase 2：Rust IPC ROUTER Server

- Rust 负责 IPC ROUTER、poll、请求/响应队列、socket 文件清理与安全关闭；
- Python facade 保留 route dict、`ZmqRequest`、handler 调度和 `run_in_worker`；
- 使用 bounded request/reply channel 实现明确的 backpressure；
- 队列满时立即返回 `{ "success": false, "error": "server overloaded, please retry" }`；
- 可按 Role 或仅按 MemoryManager 进行灰度。

该阶段替换现有最复杂的 Python 路径：`IPC ROUTER + ThreadPoolExecutor + inproc PUSH/PULL reply bridge`。

### Phase 2 实现与微基准结果（2026-07-24）

已完成可灰度的最小实现：

- Rust `RustIpcRouter` 在独立 owner thread 中独占 IPC `ROUTER` 的 `poll/recv/send`；
- Rust 收到请求后仅在持有 GIL 的极短时间内调用 Python callback；Python callback 只做 MessagePack 解码和 executor 入队，不等待 handler；
- Python dispatcher 保持原有 route lookup、`ZmqRequest`、worker loop 选择、async handler、错误包装和 `__queue_ms__` 语义；handler 完成后通过 Rust bounded reply channel 回传，Python worker 不直接触碰 ROUTER socket；
- 初版曾采用“每轮最多发送 8 个 reply + 仅轮询 ROUTER ingress（10ms timeout）”的调度。真实流式负载中，reply channel 到达无法唤醒 owner，且 egress backlog 会被 8 条预算切成多轮，造成 TTFT/E2E 严重退化；
- 已改为 Unix socket pair wakeup FD 与 ROUTER socket 一起 `poll`：Python dispatcher 成功入队 reply 后立即写 wakeup byte，Rust owner 先排空全部当前 reply 再接收 ingress；取消 timer-based reply discovery 和 8 条预算。ROUTER 仍保持 Rust 单线程所有权，reply channel 仍有界并保留背压；
- Rust 端累计记录 `reply_count`、reply 入队到 ROUTER `send_multipart` 的平均/最大等待时间（`egress_stats`），服务停止时由 Python 输出，用于定位 egress 排队而不在 hot path 逐帧打印日志；
- 通过 `__OMNI_FLOW_USE_RUST_ZMQ_IPC_SERVER__=1` 启用；扩展缺失或版本不支持时自动回退到 pyzmq ROUTER；`__OMNI_FLOW_USE_RUST_ZMQ_IPC_CLIENT__` 保持独立，可固定为 Python 以隔离 server 效果。

在 `sglangenv`（Python 3.11.12、pyzmq/msgpack 可用）中，以 production `ZmqServer`、IPC MessagePack envelope 和 `/echo` async handler 运行微基准。参数固定为：并发 128、每轮 128 请求、5 rounds、payload 256 B、handler worker 32。采用 `Python -> Rust -> Python -> Rust -> Python -> Rust` 交替顺序，避免连续运行的热状态偏差。

| 指标 | Python ROUTER，3 次均值 | Rust ROUTER，3 次均值 | Rust 相对变化 |
| --- | ---: | ---: | ---: |
| RTT avg | 37.07 ms | 27.05 ms | -27.0% |
| RTT p50 | 37.62 ms | 25.50 ms | -32.2% |
| RTT p95 | 51.39 ms | 39.65 ms | -22.8% |
| RTT p99 | 59.66 ms | 51.02 ms | -14.5% |
| Throughput | 1683.84 req/s | 2010.29 req/s | +19.4% |

逐轮吞吐为 Python `1679.147 / 1682.051 / 1690.311 req/s`，Rust `2060.553 / 1969.971 / 2000.344 req/s`；Rust 三轮均具有更高吞吐和更低的 RTT avg/p50/p95。结论是：在轻量 IPC RPC 路径上，Phase 2 Rust ROUTER 已展示稳定的正向收益；但该微基准不包含 SGLang、Graph、HTTP 或长生命周期同步 ACK，不能直接等价为端到端 TTFT/E2E 收益。

运行 `python -m unittest omni_flow.utils.test_zmq_server_protocol` 的协议回归结果为 `Ran 5 tests ... OK`，并确认 Rust ROUTER 测试实际启用（日志包含 `Rust IPC ROUTER server enabled` 和 `Rust IPC ROUTER started`）。覆盖 TCP JSON、IPC MessagePack、空 delimiter、`__queue_ms__`、unknown route、handler exception 与 Rust IPC ROUTER round-trip。测试中的预期 handler exception 日志和 asyncio teardown warning 不影响断言通过；teardown warning 应在后续单独治理。

#### Phase 2 端到端 A/B：reply egress 修复后的结果（2026-07-24）

端到端验收固定 Python IPC client（`transport_mode=python`），只切换 `router_mode`；两组均使用并发 16、256 请求、warmup 5、prewarmup 8、`max_new_tokens=128`、温度 0、`top_k=1`、`ignore_eos=true`，每组请求均全部成功。优化前 Rust ROUTER 的吞吐仅 `3.831 req/s`、TTFT avg `2115.70 ms`、TTFT p95 `3118.33 ms`、E2E avg `4048.34 ms`；根因即上述 10ms poll 与单轮 8 reply 限制。

修复后 Rust 的三次运行结果为：

| 指标 | Rust run1 | Rust run2 | Rust run3 | Rust 平均 |
| --- | ---: | ---: | ---: | ---: |
| Throughput (req/s) | 7.636 | 7.349 | 7.467 | 7.484 |
| TTFT avg (ms) | 562.40 | 573.60 | 566.70 | 567.57 |
| TTFT p95 (ms) | 1159.14 | 825.76 | 838.71 | 941.20 |
| TPOT avg (ms) | 10.74 | 10.65 | 10.87 | 10.75 |
| E2E avg (ms) | 2026.56 | 2079.90 | 2068.86 | 2058.44 |
| E2E p95 (ms) | 2541.54 | 2526.50 | 2331.56 | 2466.53 |

修复相对初版 Rust ROUTER：吞吐 `+95.4%`，TTFT avg `-73.2%`，TTFT p95 `-69.8%`，E2E avg `-49.2%`。与已有 Python baseline 两次均值（吞吐 `7.466 req/s`、TTFT avg `571.99 ms`、TPOT avg `10.50 ms`、E2E avg `2059.26 ms`）相比，修复后 Rust 已在均值上持平：吞吐 `+0.2%`、TTFT avg `-0.8%`、E2E avg `-0.0%`；TTFT p95 受 Rust run1 的 `1159.14 ms` 尖峰影响仍高于 Python 两次均值，需继续关注尾延迟。

微基准的优化版本（3 rounds × 128 并发 × 128 requests、32 workers）也验证了 egress 工作正常：吞吐 `2059.896 req/s`，RTT avg/p50/p95/p99 分别为 `32.433/28.494/72.601/75.453 ms`；累计 416 个 response 的 reply 入队到 ROUTER send 平均等待 `311.9 us`、最大 `14.52 ms`。协议回归在 Rust ROUTER 实际启用状态下通过：`python -m unittest omni_flow.utils.test_zmq_server_protocol`，`Ran 5 tests ... OK`。

结论：Rust ROUTER 不再是当前端到端退化来源，但尚未显示稳定的 E2E 领先；瓶颈已回到 Python 控制流调度、频繁流式回调与 GIL/跨线程切换。

#### 下一轮优化优先级

1. **先补齐低开销分段打点，再修改热路径。** 采样/累计记录 Rust recv→获取 GIL、Python MessagePack decode+executor submit、executor queue、投递 target asyncio loop、handler 结束→reply encode、reply 入队→ROUTER send（已有）各段的 avg/p95/p99；重点解释 `entry_to_backend_ttft_ms` 中相对模型 TTFT 多出的约 200～300ms。
2. **优先尝试流式 callback coalescing。** 日志显示 128 output tokens 通常产生约 71～92 次 callback。首 token、finish、error 必须立即发送；中间 token 可按“累计 4 token 或 10ms”先做灰度，再测“8 token 或 20ms”。需确认下游按 delta 文本拼接、能够接受 chunk；涉及 token-level stop/tool parser 的路径保持逐 token 行为。该项预计最可能改善 c16/c32 的吞吐与 TPOT p95。
3. **高并发下批量交付 Rust ingress。** 在同一次 ROUTER poll 就绪时非阻塞 drain 多个 ingress，最多按 16 帧或约 200us 预算聚批；一次获取 GIL 后调用 Python batch callback，批量 decode/submit。低 QPS 或仅一帧时立即派发，禁止引入固定聚合等待，以避免伤害单请求 TTFT。
4. **为轻量控制路由缩短调度链。** 当前每帧需经历 Rust owner→Python callback→`ThreadPoolExecutor`→`run_coroutine_threadsafe`→target loop→handler→worker→Rust reply。应先按 route 分类；对 `/_omni_flow_`、health、普通 ACK 等轻量路由，评估直接投递对应 asyncio loop，并在 future completion callback 异步提交 reply，避免 executor worker 阻塞 `future.result()`。MemoryManager `/request` 等重型同步路径继续走既有 executor 语义。
5. **最后再评估优先级 reply 队列。** 所有 reply 当前共用一个 FIFO；若 callback coalescing 后仍有 p95 尖峰，再由 Python handler 显式标注 high/normal，将首 token、finish、error、ACK 优先于普通 streaming chunk。由于需定义稳定的业务帧分类，不作为第一步。

每一轮只改变一个开关，按 Python/Rust 交替顺序各至少 3 次运行，并固定 contract；比较 throughput、TTFT p50/p95、TPOT p95、E2E p95、每请求 callback 数，以及上述分段 p95/p99。若 callback 聚合没有降低 callback 数或未改善 p95，应停止该方向，转向 ingress batching/轻量路由直投。

#### Phase 2 端到端 A/B：Rust client + Rust ROUTER（2026-07-26）

本轮比较 `results_python_zmq1/omniflow_c16.json` 与 `results_rust_client_server/omniflow_c16.json`。两组均为 C=16、N=256、warmup=5、prewarmup=8、`max_new_tokens=128`，且均为 256/256 成功。日志确认 Rust IPC client 和 Rust IPC ROUTER 均实际启用。

| 指标 | Python ZMQ | Rust client + Rust ROUTER | Rust 相对变化 |
| --- | ---: | ---: | ---: |
| Wall time | 34.19 s | 31.31 s | -8.4% |
| Throughput | 7.342 req/s | 8.017 req/s | +9.2% |
| Output throughput | 939.81 tok/s | 1026.22 tok/s | +9.2% |
| TTFT avg | 588.26 ms | 555.75 ms | -5.5% |
| TTFT p95 | 851.72 ms | 860.34 ms | +1.0% |
| TPOT avg | 10.89 ms | 10.16 ms | -6.7% |
| TPOT p95 | 13.86 ms | 11.19 ms | -19.3% |
| E2E avg | 2121.51 ms | 1947.89 ms | -8.2% |
| E2E p95 | 2362.45 ms | 2120.08 ms | -10.3% |

结论：Rust 双端 IPC 在真实负载下已取得约 8%～9% 的端到端吞吐/E2E 改善，但收益显著小于轻量 `/echo` IPC microbenchmark。原因不是 Rust ROUTER 失效，而是当前主耗时已不在 socket 收发：单请求 E2E 的大部分时间位于 TTFT 之后的 128-token decode 与流式交付；模型 prefill/decode、dynamic batching、Python graph 控制流、GIL、`ThreadPoolExecutor`、跨 asyncio loop 投递，以及每个流式 chunk 的 JSON/HTTP write 仍保持在 Python 路径。

Rust Phase 2 仅迁移 IPC ROUTER 的 poll/recv/send owner；请求仍经过 Rust owner → Python callback/MessagePack decode → Python executor → `run_coroutine_threadsafe` → worker loop handler → Python reply encode → Rust reply queue。因此仅降低 transport 的部分开销，受 Amdahl 定律约束。TTFT p95 未改善也表明尾延迟主要来自 batching、模型/控制流调度，而非单纯的 ZMQ socket owner。

本轮结果未提供 `benchmark_id`、`server_manifest`，并且 JSON 内 transport/router mode 均为 `unspecified`，故上述数值应视为有效观测而非严格因果归因。后续 A/B 必须固定 CPU affinity、模型与服务参数，并使用 Python/Rust 交替、多次重复的四组矩阵：Python client + Python ROUTER、Rust client + Python ROUTER、Python client + Rust ROUTER、Rust client + Rust ROUTER，以分离 client/server 的独立贡献。

后续优化优先级仍为：流式 callback coalescing（首 token/finish/error 立即发送，中间 token 按 token 数或短时间窗口聚合）、Rust ingress 批量交付，以及轻量控制路由绕过 executor 的同步等待；继续单独优化 ZMQ socket 本身预计只能带来有限增益。

#### Rust ZMQ 与 Python 业务线程/GIL 解耦方案（2026-07-26）

当前 Rust client 的 `ipc_rpc` 已在 `allow_threads` 内执行阻塞的 ZMQ `send/poll/recv`，Rust ROUTER 也保持 socket single-owner；因此 socket I/O 本身不会长期持有 GIL。当前剩余的关键竞争点是 Rust ROUTER 每收到一个 ingress frame 都调用 `Python::with_gil()`，随后在 Python 内完成 MessagePack decode、route lookup、`ThreadPoolExecutor.submit` 与跨 asyncio loop 投递。流式生成会放大这条逐帧控制路径的 GIL、线程切换和 Python 对象创建成本。

目标架构应保持 Rust owner 独占 ROUTER，并将 ingress/egress 都建模为有界 mailbox：`Rust ROUTER recv → Rust ingress bytes queue + wakeup FD → Python batch dispatcher → asyncio/worker mailbox → handler → Rust egress reply queue → Rust ROUTER send`。Rust owner 不应在每一帧的 hot path 同步调用 Python；Python worker 也不可直接操作 ROUTER socket。每层队列必须有容量、过载回复与累计观测指标，禁止用无界队列掩盖 GIL 竞争。

建议分阶段实施：

1. **Rust ingress batching（优先）**：同一次 ROUTER poll 就绪后非阻塞 drain 多帧，将原始 `(identity, payload)` 放入 Rust bounded ingress queue；Python dispatcher 被 wakeup 后一次获得 GIL 并 drain 最多 8～16 帧或约 100～200us 预算，再批量 decode/route/submit。低 QPS 只有单帧时立即投递，禁止固定聚合等待，避免伤害单请求 TTFT。首 token、finish、error 应有低延迟 bypass 或优先级。
2. **轻量 route direct-to-loop**：对 `/_omni_flow_`、health、ACK、timeline control 等轻量 route，避免 `ThreadPoolExecutor → future.result()` 同步等待；直接通过 `target_loop.call_soon_threadsafe` 创建 task，并在 completion callback 中编码 reply、提交 Rust egress queue。`/request`、MemoryManager 等重型或可能阻塞的 handler 暂保留 executor 隔离语义。
3. **流式 callback coalescing**：首 token、finish、error 与语义 token 立即发送；普通中间 token 按 4 token 或 5～10ms 窗口聚合后再交付。该项同时减少 Rust→Python ingress、GIL acquisition、Graph frame、JSON encode 和 HTTP chunk write 次数，预计比继续优化 socket 更可能改善 TPOT/E2E。必须确认下游可消费 delta 文本；stop/tool/trigger 等 token-level 语义路径保持逐 token。
4. **协议下沉边界**：Rust 仅理解稳定的 transport envelope、admission control、队列优先级、背压和 trace timestamp；不要过早在 Rust 复刻 GraphCall、模型或 MemoryManager 的业务协议，避免双实现带来的兼容性风险。

实施前先补低开销累计/采样指标：Rust recv→ingress enqueue、ingress queue wait、GIL acquire wait、batch size、Python decode+submit、executor queue wait、target-loop enqueue、handler duration、reply queue wait，以及每请求 callback 数。每轮只改一个开关，Python/Rust 交替至少 3 次；验收除 throughput 外必须比较 TTFT/TPOT/E2E p95/p99。若 callback 数未下降或 p95 未改善，应停止当前方向并转向下一层调度瓶颈。

#### GIL 竞争的进一步优化方案（2026-07-27）

当前 Rust IPC client 已在 `allow_threads` 内完成阻塞 `send/poll/recv`，Rust IPC ROUTER 也已保持 socket single-owner；因此继续微调 ZMQ socket 本身的收益有限。主瓶颈是 Rust/Python 控制路径中仍存在的 GIL 获取、Python 对象创建、`ThreadPoolExecutor` 中转和跨 asyncio loop 投递。当前实际链路为：

```text
Rust ROUTER owner recv
  -> Python::with_gil + 构造 PyList/PyBytes
  -> _on_rust_ipc_requests: MessagePack decode + executor.submit
  -> _rust_ipc_dispatch executor worker
  -> run_coroutine_threadsafe
  -> target asyncio loop handler
  -> Python MessagePack encode + Rust reply queue
  -> Rust ROUTER owner send
```

其中 Rust owner 虽已按 `max_ingress_batch` 将多个 ingress 合并为一次 `Python::with_gil`，但仍会同步等待 GIL；Python callback 内还执行解码、队列检查和 executor submit。流式请求的高频 callback 会放大该路径的 GIL 竞争。`_rust_ipc_dispatch` 中 executor worker 的主要工作是调用 `run_coroutine_threadsafe(...).result()` 同步等待 handler，而非执行业务本身，额外引入线程调度、上下文切换和长时间占用 worker slot。

优化目标架构：

```text
Rust ROUTER recv
  -> Rust bounded ingress mailbox + wakeup FD
  -> Python ingress dispatcher pull/drain batch（空闲等待释放 GIL）
  -> target asyncio/worker-loop task mailbox
  -> async handler completion callback
  -> Rust bounded egress mailbox + wakeup FD
  -> Rust ROUTER send
```

约束保持不变：ROUTER 继续仅由 Rust owner 使用；Python handler/worker 不直接触碰 ROUTER；Rust 不理解 `FrameMessage`、Graph 或 MemoryManager 业务协议；所有 mailbox 都必须有容量、过载回复和累计观测指标。

实施优先级：

1. **Rust ingress mailbox（P0）**：移除 Rust owner 热路径上的 `Python::with_gil` 与同步 Python callback。owner 将 `(identity, payload, recv_ts)` 放入有界 Rust ingress queue，并通过 wakeup FD 唤醒 Python dispatcher；dispatcher 调用 Rust `recv_ingress_batch(max_items, timeout)` 等待/拉取请求，阻塞等待必须释放 GIL。被唤醒后立即 non-blocking drain 已到达帧，不增加固定聚合等待；低 QPS 单帧必须立即派发。queue 满时 Rust owner 直接返回兼容的 `{ "success": false, "error": "server overloaded, please retry" }` MessagePack reply。
2. **Direct-to-loop dispatch（P1）**：对 Rust server 路径移除 `_ipc_executor -> future.result()` 同步中转。dispatcher 按 route 选择 `self.loop` 或 `worker_loop`，通过 `call_soon_threadsafe` 创建 task；task completion callback 在目标 loop 内处理 result/exception、编码 MessagePack 并提交 Rust egress reply。需用每请求 state 保证 timeout、cancel 和 completion 至多发送一次 reply；先以 feature flag 灰度轻量路由，再覆盖 `/_omni_flow_`。
3. **Route policy 与显式 admission（P2）**：将 `/health`、旧 callback ACK 等 immediate route 直接应答；timeline/control 等 light-async route 直投 loop；MemoryManager `/request` 和可能阻塞的业务 handler 保留隔离策略。停止依赖 `ThreadPoolExecutor._work_queue.qsize()` 私有近似值，改为显式维护 ingress depth、scheduled/running handler、egress depth 和 reject count；注意 `ThreadPoolExecutor(max_workers=None)` 在 CPython 中仍会使用默认上限，并非真正无界。
4. **发送侧流式 callback coalescing（P3，端到端上限最高）**：首 token、finish、error 和带 stop/tool/parser 语义的 token 立即发送；普通中间 delta 先灰度“累计 4 token 或最多 5ms”，再测“8 token 或最多 10ms”。必须在了解 `FrameMessage` 语义的发送侧实施，不能在通用 ZMQ bytes 层盲合并；确认接收方按 delta 拼接且不依赖逐 token 触发后才扩大范围。该项同时减少 RPC、GIL 获取、MessagePack、Graph frame 和 HTTP chunk write 次数。
5. **CPU affinity 仅作为辅助实验变量**：将 Rust owner、Python ingress dispatcher、IO loop、worker loop、模型控制线程和 HTTP streaming writer 固定到不同物理核并避免 SMT sibling 混用；它不能消除 GIL，但可降低调度抖动。所有 A/B 固定 affinity、NUMA、模型参数、并发、token 长度和 warmup。

实施前补充低开销累计/采样指标，不在 hot path 逐帧打印：Rust recv→ingress enqueue、ingress queue wait、dispatcher batch size、dispatcher wake→decode/route、target-loop schedule wait、handler duration、handler complete→reply enqueue、reply enqueue→ROUTER send、每请求 callback 数。验收固定 Python/Rust 交替至少 3 次，比较 throughput、TTFT/TPOT/E2E p50/p95/p99 与上述分段指标；若 ingress queue wait 很小而 target-loop queue/handler duration 较高，应停止继续优化 transport，转向 callback coalescing、Graph 调度或 HTTP 输出路径。

#### Rust ingress mailbox 首次端到端结果（2026-07-27）

重新以 `maturin develop --release` 安装扩展后，运行时 `RustIpcRouter` 已确认导出 `recv_ingress_batch`；此前旧 site-packages 扩展缺少该接口，导致 Python ingress dispatcher 退出、MemoryManager IPC 请求超时的版本不匹配问题已消除。随后单次 C=16 端到端运行产物为 `bench_single/results/omniflow_c16.json`，结果如下：

| 指标 | 数值 |
| --- | ---: |
| 请求数 / 成功数 | 256 / 256 |
| warmup 剔除后样本 | 251 |
| 输出 token | 每请求均为 128 |
| Wall time | 32.01 s |
| Throughput | 7.842 req/s |
| Output throughput | 1003.81 tok/s |
| TTFT avg / p50 / p95 / max | 538.88 / 535.98 / 647.96 / 807.41 ms |
| TPOT avg / p50 / p95 / max | 10.68 / 10.52 / 13.43 / 15.22 ms |
| E2E avg / p50 / p95 / max | 1992.41 / 1965.64 / 2417.22 / 2432.93 ms |

本次请求全部 HTTP 200、无 error、无缺 token，表明新 ingress pull dispatcher 的功能链路正常工作。TPOT p95 仅 13.43ms，流式 decode/交付阶段总体稳定；E2E 均值基本符合 `TTFT + 127 * TPOT`，剩余固定开销来自 Graph/HTTP 流式与首尾帧处理。因此继续优化 socket 的预期收益有限，发送侧 callback coalescing 仍是改善 TPOT/E2E 的主要方向。

TTFT 仍有后段抬升：全请求 TTFT 标准差 90.59ms，11 个请求高于 700ms；前 5 条约 501--508ms，而最后 5 条约 789--807ms。该现象指向 prefill/dynamic batching、Python Graph/loop 调度或后段队列积压，需用 ingress queue wait、dispatcher batch size、target-loop schedule wait 与 handler duration 分段指标进一步归因。

此 JSON 的 `benchmark_id`、`transport_mode`、`router_mode` 均为 `unspecified`，且 `server_manifest=null`，因此只能作为“新接口已端到端可用、性能处于较好历史区间”的有效观测，不能用于严格因果 A/B。后续应固定 CPU affinity、NUMA、模型与请求计划，按 Python/Rust client × Python/Rust ROUTER 四组矩阵交替运行，每组至少 3 次，并记录完整 manifest；比较 throughput、TTFT/TPOT/E2E p50/p95/p99 及上述分段指标。

### Phase 3：Rust TCP ROUTER/DEALER

- Rust 实现 TCP ROUTER server 和临时 DEALER client；
- TCP wire protocol 继续使用 JSON，确保历史 Python peer/异构进程兼容；
- 仍保持“一请求一个临时 DEALER”的并发正确性；
- 不在没有 request correlation id 的前提下共享并发 DEALER。

### Phase 4：可选的 PUSH/PULL mailbox

仅对不需要同步 ack 的场景评估 mstar `PUSH/PULL + eventfd`：

- timeline/metrics；
- 异步事件通知；
- compute future 完成后的 wakeup。

不用于当前 `ZmqTransport` 和 MemoryManager RPC，除非单独设计 request/reply correlation、幂等性、重试与超时回收。

## 6. 正确性与性能要求

### 6.1 超时与响应隔离

IPC DEALER 一次请求超时、发送失败、接收失败或解码失败后，必须立刻从当前线程的连接池移除并关闭。否则迟到响应会留在 socket 接收队列，被下一次请求错误读取。

### 6.2 ROUTER 所有权

ROUTER socket 必须严格 single-owner。worker/handler 只提交 reply，不可直接调用 ROUTER `send`。这是避免 libzmq 非线程安全问题的必要条件。

### 6.3 Backpressure

不能因为 Rust 化而保留无界堆积：

- request/reply channel 应有可配置上限；
- 记录 queue depth、reject count、request queue time、handler duration；
- 超载时快速失败而不是让客户端超时；
- 根据 MemoryManager 与 Role 的实际负载分别配置队列容量/并发上限。

### 6.4 生命周期

关闭顺序必须保证：

1. 停止接收新 IPC/TCP 请求；
2. 处理或取消排队任务；
3. 保证已开始 handler 能提交最后响应，或明确取消；
4. 停止 Python loop 调度；
5. join Rust owner thread；
6. 最后关闭 socket/context 并清理 IPC socket 文件。

任何阶段都避免先销毁 asyncio loop、再等待依赖该 loop 完成的 handler，从而造成 shutdown hang。

## 7. 风险与缓解

| 风险 | 缓解措施 |
| --- | --- |
| Rust/Python 编码不兼容 | Phase 0 固化 JSON/MessagePack wire-level contract tests；首期不统一编码 |
| Python async callback 死锁 | Rust socket owner 与 Python handler loop 分离；不持 GIL 等待；统一 reply channel |
| timeout 后 response mismatch | 任何异常均 discard IPC DEALER；加入迟到响应回归测试 |
| libzmq socket 跨线程崩溃 | ROUTER single-owner；worker 仅写 channel |
| Rust 扩展构建/部署复杂度 | 使用 maturin；安装脚本先可选构建并允许 feature flag fallback 到 Python |
| 性能收益不明显 | Phase 1 前后压测，以 CPU、TTFT、p99、context switch 为准；不达标不扩展迁移范围 |
| 改动影响 MM 高风险路径 | 先灰度 IPC client，再单独灰度 MM IPC server，保留 Python fallback |

## 8. 决策

1. 采用“Rust RPC transport + Python async handler facade”路线；
2. 不直接复用 mstar 的 PUSH/PULL mailbox 替换现有 RPC；
3. 第一优先级为 Rust IPC client，其次为 Rust IPC ROUTER server；
4. TCP 保持后置，待 IPC 压测确认收益和稳定性后推进；
5. 所有迁移阶段必须可通过 feature flag 回退到当前 Python `ZmqServer`。


export BENCHMARK_ID=rust-ipc-router-c16-v1
export TRANSPORT_MODE=python
export OMNI_FLOW_IPC_ROUTER_MODE=rust
export SERVER_MANIFEST="$BENCH_DIR/logs/router_rust.manifest.json"

unset __OMNI_FLOW_USE_RUST_ZMQ_IPC_CLIENT__
export __OMNI_FLOW_USE_RUST_ZMQ_IPC_SERVER__=1

bash "$BENCH_DIR/start_omniflow_single.sh"


export BENCHMARK_ID=rust-ipc-router-c16-v1
export CONCURRENCIES=16 NUM_REQUESTS=256 RUNS=3
export TRANSPORT_MODE=python
export OMNI_FLOW_IPC_ROUTER_MODE=rust
export SERVER_MANIFEST="$BENCH_DIR/logs/router_rust.manifest.json"

export __OMNI_FLOW_USE_RUST_ZMQ_IPC_CLIENT__=1
export __OMNI_FLOW_USE_RUST_ZMQ_IPC_SERVER__=1

RESULT_DIR="$BENCH_DIR/results_router/rust" \
  bash "$BENCH_DIR/run_sweep.sh" omniflow

python -m omni_flow.utils.bench_zmq_ipc_router \
  --client-mode rust \
  --server-mode rust \
  --rounds 5 \
  --requests 512 \
  --concurrency 32

python -m omni_flow.utils.bench_zmq_ipc_router \
  --client-mode python \
  --server-mode python \
  --rounds 5 \
  --requests 512 \
  --concurrency 32
```
{
  "results": [
    {
      "client_mode": "rust",
      "concurrency": 32,
      "latency_ms": {
        "avg": 3.272,
        "p50": 3.395,
        "p95": 4.126,
        "p99": 4.538
      },
      "payload_bytes": 256,
      "requests_per_round": 512,
      "rounds": 5,
      "rust_server_egress": {
        "avg_queue_to_send_us": 12.761,
        "max_queue_to_send_us": 85.511,
        "reply_count": 2624
      },
      "server_mode": "rust",
      "server_workers": 32,
      "throughput_req_per_s": 7334.564,
      "warmup_requests": 64
    }
  ]
}
```

```
{
  "results": [
    {
      "client_mode": "python",
      "concurrency": 32,
      "latency_ms": {
        "avg": 13.389,
        "p50": 13.549,
        "p95": 15.805,
        "p99": 16.811
      },
      "payload_bytes": 256,
      "requests_per_round": 512,
      "rounds": 5,
      "server_mode": "python",
      "server_workers": 32,
      "throughput_req_per_s": 2303.323,
      "warmup_requests": 64
    }
  ]
}
```