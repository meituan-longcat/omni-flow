# 最小 Rust Role 图 benchmark

`entry.graph_call.run → worker.interface.constant → entry.wait_outputs`

图和 Role 直接使用 `omni_flow.control_flow`。运行前须安装本仓库的
Rust 原生扩展，见 [Rust 控制流安装说明](../../control_flow/README.md)。
worker 仅返回整数 `1`；真实 Entry/Role、HTTP、原生 IPC/TCP、Redis、
请求准入与资源清理保留。默认启用真实 MemoryManager，CPU/HBM 池容量为 0，
没有模型、Tensor 分配或 Tensor 数据传输。

```bash
source omni_flow/deploy/create_env.sh
"${PYTHON}" -m benchmark.control_flow.benchmark \
  --control-only --concurrency 1 4 8 16 32 64 \
  --requests 1024 --warmup 128 --repeats 1 \
  --output artifacts/minimal-role-service/my-run
```

上述命令独立启动 Redis、Ray、Entry 和 worker，不启动 MemoryManager。
默认只跑一轮。不带 `--control-only` 时才启用真实 MemoryManager；多轮运行时每轮独立启动，
第二轮倒序扫并发。
输出目录必须尚不存在。`--reuse-services --repeats 1` 可运行一次完整启动，
用于在同一服务生命周期内重复并发扫描。

原生扩展不可用时会明确报错。并发允许超过 64，饱和测试保持
`config.yaml` 中 Entry/worker 的运行上限 64 和 `resource.yaml` 的资源配置，
增加的请求在准入队列等待。

下面的命令只运行 control-only，覆盖 `1、4、8、16、32、64` 及
`128、256、512`；独立启动三次，交替并发扫描方向。控制器核对每次启动的
源码、原生扩展指纹、资源配置和 CPU 亲和性一致，再合并完整结果。

```bash
"${PYTHON}" -m benchmark.control_flow.benchmark \
  --control-only --concurrency 1 4 8 16 32 64 128 256 512 \
  --requests 1024 --warmup 128 --repeats 3 \
  --output artifacts/minimal-role-service/saturation
```

`resource.yaml` 中的 CPU 数是 Ray 的预留数量；实际进程 CPU 亲和性同时记录在
`environment.json`。饱和并发扩大请求数，不扩大服务资源或运行槽位。

计时从独立客户端发出 HTTP 请求前开始：`value` 是收到完整 WAIT 行的延迟，
`finish` 是收到 SYSTEM_FINISH 行的延迟，`eof` 是 HTTP 响应读完的延迟。
吞吐按整批成功请求数除以 wall time 计算，预热不计入统计。
所有请求验证恰好 `wait → finish`、`value=1` 及 SYSTEM_FINISH；错误或超时
保存原始记录并让实验失败。EOF 不等于 worker 资源已经清理，批次结束后会
额外等待所有上下文、句柄、准入和清理索引排空，再关闭服务。

产物包含请求原始样本、批次/合并统计、服务快照、日志、清理结果、源码 hash、
工作区 diff 和 SGLang 版本。Timeline、Request Trace 和诊断探针关闭。
多次独立启动的共同测量条件另存为 `service-identity.json`。

按 Ctrl-C 或向控制器发送 SIGINT/SIGTERM，会完成当前轮的所有并发档位、
排空和服务关闭后停止，不启动下一轮；重复发送这些信号仍会等待清理。
也可创建 `OUTPUT.stop` 文件（或用 `--stop-file` 指定路径）请求相同的停止行为。
服务子进程与控制器使用独立进程组，终端信号不会中断服务清理。
`run-result.json` 区分计时、排空和关闭是否完成；多次独立启动另有
`sweep-result.json` 记录完成的轮数。不完整结果会报出缺失产物或失败原因，
不会并入统计，之前已经完整结束的轮次仍保留。SIGKILL 无法执行这些清理保障。

`--control-only` 可关闭数据资源边界：仅启动真实 Entry 和 worker，注入只允许
JSON 标量和容器的 ControlOnlyMemory；无 MM actor/client/RPC。Role 的准入、取消、
调度和资源释放状态机仍保留。该模式测量的是关闭数据流后的控制面端到端延迟。

每个请求使用独立 session。remote context 保留期和 replay/admission 容量沿用
被测框架的默认值；固定并发的长期测试还应检查这些保留策略的影响。


## Model-free streaming overhead

Use a real async `generate` that yields integers `0..127`, one scalar per
frame, without sleeps, model initialization, tokenization or GPU computation:

```bash
python -m benchmark.control_flow.benchmark \
  --stream-items 128 --concurrency 32 --requests 256 --warmup 32 --repeats 3 \
  --output artifacts/minimal-role-service/stream128
```

The default real MM, separate Entry/worker processes, native graph-call owner,
stream delivery/ACK and resource drain remain enabled. Add `--control-only`
to remove MM startup and metadata wrapping while retaining the remote graph
and its lifecycle. `--stream-items 1` provides the same async
streaming path with one output to distinguish request setup from per-frame cost.
`--reuse-services` repeats loads within one launch; by default repeats use
independent service startups. This measures the inline-scalar framework floor,
not the cost of KV/history preparation, tensor/RDMA transport or a real backend.

`value` is client TTFT; `stream` spans first to last scalar; `tpot` is that span
/ (output count - 1), or zero for one output; `tail` spans last scalar to HTTP
EOF. All 128 values, order, frame count and final SYSTEM_FINISH are validated.
Raw client timestamps allow separate concurrency and output-gap analysis.
The built-in Entry token log does not count this integer `value` field; use the
client metrics rather than its token-based TTFT/TPOT log for this experiment.

Streaming mode uses the native `graph` HTTP route and verifies its strong type
at startup. `--python-http` explicitly measures the old custom Python HTTP
adapter for comparison. `--generation-probe` records generator entry, input
resolution, output wrapping and yield/resume timestamps in the final worker
snapshot; use a separate run and do not label yield/resume residuals as pure GIL.
`--plain-output` yields direct inline JSON integers instead of MM output
wrappers, while retaining real MM startup/input/lifecycle. This isolates the
result-adapter boundary and is not representative of tensor outputs.

### 分层消融（仅用于诊断）

`python -m benchmark.control_flow.ablation --layer local --output <dir>`
运行独立客户端与原生 HTTP server，不创建 Control Flow、图、MM、Redis 或 Ray。
`local-cooperative` 每输出一帧交还 asyncio loop；`rpc-frame` 添加独立 worker 和
每帧一次真实原生 IPC RPC；`rpc-batch` 改为整批 RPC，只用于通信次数/缓冲方式对照。
不能将这些 mock 边界用于生产，也不能将其帧到达间隔解释为真实模型 TPOT。
`graph-local`/`graph-local-native` 添加真实 Rust 图与空资源边界，分别使用 Python
结果消费和原生 HTTP graph owner；这是显式 test mode，不能冒充完整远端角色生命周期。
正式跨进程无 MM 消融使用 benchmark 的 `--control-only --stream-items 128`。


上述命令加 `--client-shards 4 --concurrency 32` 使用4个独立客户端进程、每进程8并发，
总负载不变，避免单一客户端事件循环限制即时流式场景。正式对比统一使用该负载方式；
客户端分片不算服务端优化。每轮 warmup32，再测256条，重复3轮并验证全部128个输出。
`rpc-frame-tcp` 与 `rpc-frame` 对比TCP/IPC；`graph-local-hop` 添加有序下游激活。
真实跨进程图用 `--activation-hop --stream-items 128` 添加相同有序relay，不能通过删除
顺序契约得到更低耗时。详细结果见 [主题总结](../../.agents/skills/omni-flow-performance-optimization/references/findings.md)（原稿 `framework-layered-ablation-2026-10-10.md`，Git `4b34a759`）。

### 单接口输出 1～128 的测量

```bash
python -m benchmark.control_flow.benchmark \
  --control-only --stream-start 1 --stream-items 128 \
  --concurrency 1 --warmup 32 --requests 256 --repeats 1 \
  --output artifacts/control-flow-empty-graph/run-a
```

图中只有一个 `worker.generate` 业务接口；保留真实 Entry HTTP、Rust graph owner、
跨进程角色传输和结束排空，不加载模型、不 sleep、不创建 MM 数据资源。
`start` 是图输入；非 streaming 模式不传此参数。默认起点仍为 0，指定
`--stream-start 1` 时每条请求严格校验 1～128 的完整顺序和 SYSTEM_FINISH。
TTFT 从 HTTP 请求开始到首个有效整数；逐请求 TPOT 为 `(t128-t1)/127`。
结束帧、HTTP EOF 和 cleanup 分开记录，不能把协议 ACK 当作首输出。
性能对比须关闭 generation probe，交错独立启动，保留每次启动的原始 client JSON。
该数据度量无模型框架路径，不能替代模型性能或精度 CI。

### C128 Rust 空图流程

客户端、固定 parser 和逐帧 generate 均为 Rust；Python 仅负责启动、配置和收集结果。
Rust 合成接口位于本示例的 `native/` crate，通过显式 `benchmark` feature 链接，默认生产
构建不注册这些接口。它们只实现测量业务，不替换框架调度、取消、逐帧 ACK 或结束排空。

在已激活的 OmniFlow Python/Rust 环境、已初始化的 SGLang 子模块下执行：

```bash
bash benchmark/framework/run_empty.sh artifacts/framework-empty-c128
```

脚本按仓库构建策略生成隔离 native 库和 Rust client，不安装到共享环境。
默认三次独立服务启动，每次 warmup128、测量512请求，C128，每条请求256次输出。
Entry parser 返回固定字段，worker.generate 在每个输出前用 Rust 原生异步定时器等待10ms，
顺序 yield token ID 1～256（首个token也等待10ms），Entry直接输出NDJSON，
不经过文本detokenizer。无模型加载、forward、MM进程、KV申请和张量传输；真实Redis发现、
角色进程、HTTP和跨进程图路径均保留。`--stream-items`（1～4096）、`--stream-start`、
`--decode-delay-ms`（0～60000）、`--concurrency`、`--requests`、`--warmup`、`--repeats`
可以传给脚本覆盖默认值。延迟作用于服务端每次decode，客户端不sleep；逐帧ACK窗口仍为1。
历史零等待负载用 `--decode-delay-ms 0 --stream-start 0` 显式复现，与新负载分开记录。
`pooled-report.json` 保留原始TTFT/TPOT，同时给出扣除配置等待的残差；残差仍含定时器、
线程调度、传输和反压，不能称为纯框架CPU开销。

同一脚本的诊断对照：

```bash
# generate 在 Entry 内执行，移除远端业务角色往返；其他图逻辑仍运行。
bash benchmark/framework/run_empty.sh artifacts/framework-empty-local --local-generate
# 纯原生HTTP输出；绕过图执行，用于界定HTTP/client成本。
bash benchmark/framework/run_empty.sh artifacts/framework-empty-http --http-only
# C1 + 不同输出数，验证结果并非针对C128/256的专用路径。
bash benchmark/framework/run_empty.sh artifacts/framework-empty-c1 \
  --concurrency 1 --warmup 8 --requests 32 --stream-items 17 --stream-start 3 --repeats 1
# 仅在两个角色进程预加载指定分配器；driver/Rust client保持原分配器。
# 路径必须指向本机实际安装的库，不会自动安装或更改部署默认值。
bash benchmark/framework/run_empty.sh artifacts/framework-empty-allocator \
  --role-allocator-library /usr/lib64/libtcmalloc_minimal.so.4
```

消融改变了执行边界，只用于定位，不能作为生产优化收益，也不能与完整图结果合并。
本流程不修改生产Redis访问、不屏蔽取消、不改变ACK窗口；真实SGLang forward mask和
Data Flow KV申请是另外的实验边界，此命令不能代表它们已验收。

脚本最后生成 `run/pooled-report.json`，从原始样本合并各轮分布，拒绝失败、混合负载和未排空启动。
也可单独执行 `python benchmark/framework/analyze.py <run目录>`。

`run/startup-*/requests.jsonl` 保存 warmup 与正式请求的原始 CLOCK_MONOTONIC 时间戳和
每个NDJSON帧。TTFT=`value_ms`（客户端请求开始至首个有效值），
TPOT=`(最后有效值-首个有效值)/(输出数-1)`，单输出定义为0；`tail_ms` 到HTTP EOF。
客户端检查所有值、顺序、数量、唯一终态、终态后无输出、最终换行和请求超时，失败返回非零。
`run-result.json` 必须同时满足 success、drain_complete 和 cleanup_complete；
`services-after.json` 中 active_requests、active_handles、active_graph_calls、contexts、
quarantined_resources 均应为0。保留失败启动及原始日志，不只统计完成子集。
`environment.json`、`service-identity.json`、`workspace.patch` 记录源码、实际native/client哈希、
子模块和负载，Entry/worker实际加载的native哈希必须与driver一致；性能对照关闭timeline/request trace，交错独立启动并分别报告平均、P95和错误。

指定分配器时，`environment.json` 和 `service-identity.json` 还记录库的真实路径与SHA256，
启动后核对两个角色的 `/proc/<pid>/maps` 并保存为 `*-allocator-maps.txt`，未加载则终止测量。
该选项通过现有 `ray_actor_options.env_vars.LD_PRELOAD` 传递，保留原有preload；
其他部署也可通过同一通用env配置使用，但需要各自的模型、内存高水位和长稳验收。
分配器覆盖角色进程中的Rust/C/Python分配，不改变图、ACK或取消协议。
局部和端到端对照及未验证范围见 [性能对照](../../../benchmark/framework/results.md)。

### 空图附加真实 KV 申请

```bash
bash benchmark/framework/run_kv.sh /absolute/model/config/directory \
  artifacts/framework-kv-c128
```

脚本读取 checkpoint 的 MLA KV 布局（层数、latent/rope 宽度），只声明负载，不加载权重
或执行模型 forward。默认输入 65536 token、真实缓存命中 61440 token、page size 64、
256 次输出（1～256，每次decode等待10ms）、C128、warmup128/正式512、三次独立启动。
当前配置按各层同 slot 联合申请；
GPU KV 容量显式为 10000 页，CPU/SSD KV tier 关闭。输入 Tensor 通过原 MM Tmp producer
发布、传输和读取；Compute 本地计算 page IDs，Data Flow 仅匹配 page IDs 和申请剩余页。
启动时用原生 producer 和真实 GPU 完成 fence 发布前缀；未发布的后缀实际 miss。
默认每请求 960 个命中页、68 个私有页（64 个输入 miss 页与4个输出页）。

`--kv-tokens`、`--kv-hit-tokens`、`--kv-page-size`、`--kv-slots`、`--kv-device`
声明实际负载/容量。`--kv-skip-prepare` 保留 Tensor 链路而跳过 KV 申请，只用于定位；
不能把它与完整 KV 结果合并。空图脚本继续独立保留。

KV 逐请求阶段保存在 `services-after.json` 的 worker `kv_workload.rows`，与客户端原始时间戳共同检查命中数、读/私有页数、
输出顺序、错误、排空和清理。阶段位于 TTFT 内，不与 TTFT 重复相加；正常与详细探针运行
分开记账。不同输出活跃并发下的 TPOT 不可直接比较，完整 C128 输入并发不代表始终有
128 条输出流同时活跃。本流程不等于真实模型精度或推理性能 CI。


## 统一原生 client 与计时（2026-11-24）

默认 client、`--client-shards` 和可选的 `--rust-client` 现均复用
`benchmark/client` 的 Rust IO owner，身份为
`rust-client-send-to-drain-v1`。先构建
`cargo build --release -p omni-benchmark-client`，或设置
`OMNI_FLOW_BENCHMARK_CLIENT`。`omni-framework-benchmark` 保留原 CLI 作为输入与
离线结果适配，也支持共享 `--plan`；不再维护另一套 HTTP/计时实现。

Python 仅准备请求、启动原生进程及分析结果。多进程分片的连接、预热/正式屏障、
限时、信号取消和传输排空都由 Rust 推进。每档并发预热仍为
`max(concurrency, warmup)`；正式吞吐窗口取所有原生分片正式批次起止，包含失败，
不再从成功响应的最早/最晚样本反推窗口。不同主机/boot 时钟不能混合。

连接初始化、预热、文件落盘与离线校验独立于正式计时。`value`、`finish`、
`eof` 使用共享原生事件时钟；单输出没有可观测 TPOT，记录为 `null`。
保留 WAIT 数量/值、SYSTEM_FINISH、EOF、真实服务排空与关闭检查。
`environment.json` 记录实际 client SHA 与计时身份；原始原生计划/事件保存在
`native-r*-c*/shard-*`。历史 client 边界不能与该身份直接混合比较。
