# Function Trace WebUI Timeline 集成设计

## 1. 目标

将 `omni_flow/control_flow/function_tracing.py` 生成的 Python 函数调用 Trace
集成到 Omni-Flow WebUI，新增 **Function Trace** 页面，以类似 Torch Profiler / Perfetto
的时间轴方式展示：

- 不同 Role 和进程；
- 进程内不同线程；
- Python 函数调用的开始时间、持续时间和嵌套关系；
- ZMQ、Memory Manager 等跨线程、跨进程 Flow；
- 函数对应的源码文件、行号和请求元数据。

该页面定位为单请求调试工具，不作为线上常开性能监控工具。

## 2. 可行性结论

可行性高。现有 Function Trace 已直接输出 Chrome/Perfetto Trace Event JSON，
其事件模型和 Torch Profiler Timeline 使用的数据模型属于同一类型，前端不需要重新定义
Trace 协议。

现有实现已经覆盖约 70% 的数据侧能力，主要缺口是：

1. WebUI 后端的 Trace 文件发现、合并和下载接口；
2. 各 Role 不共享文件系统时的远程 Trace 回收机制；
3. 浏览器端面向大量事件的高性能 Timeline 渲染；
4. 便于用户触发单请求追踪的受控入口；
5. Trace 生命周期、并发限制和性能扰动提示。

## 3. Function Trace 现有能力

### 3.1 请求级自动函数追踪

Function Trace 使用 `sys.setprofile` 和 `threading.setprofile` 自动拦截项目源码中的
Python `call`、`return` 和 `exception`，业务函数不需要逐个埋点。

追踪由请求级 `function_trace_id` 控制。未携带该字段时不会安装 profiler，因此无需额外
启动参数；如需紧急禁止进程接受 Function Trace，可显式配置
`OMNI_FLOW_FUNCTION_TRACE=off`。

请求通过 `meta.function_trace_id` 指定要追踪的 Trace。框架会将 Trace ID 随
`framework_meta` 传播到其他 Role。

### 3.2 请求上下文隔离

追踪上下文通过 `ContextVar` 保存：

- `trace_id`；
- `gc_id`；
- `session_id`。

Profiler 虽然安装在进程和线程层面，但只有绑定了目标 Trace Context 的函数调用才会
写入事件列表。这可以避免同一 Event Loop 上其他请求的事件直接混入目标 Trace。

### 3.3 Chrome Trace 完整事件

每个完成的函数调用写成 `ph: "X"` 的 Complete Event，主要字段包括：

```json
{
  "name": "omni_flow/example.py:42::generate",
  "cat": "python,llm",
  "ph": "X",
  "ts": 1780000000000000,
  "dur": 1250,
  "pid": 12345,
  "tid": 1,
  "args": {
    "file": "omni_flow/example.py",
    "line": 42,
    "function": "generate",
    "role": "llm",
    "trace_id": "trace-001",
    "gc_id": "...",
    "session_id": "..."
  }
}
```

`ts` 和 `dur` 单位为微秒，足以直接构建可缩放时间轴。

### 3.4 进程与线程元数据

导出的 JSON 包含：

- `process_name`；
- `thread_name`；
- `thread_sort_index`；
- Trace 元数据和 `dropped_events`。

因此 UI 可以按以下层级组织轨道：

```text
Role / Process
  Thread 1
  Thread 2
  executor worker
```

### 3.5 跨进程 Flow

`record_flow()` 输出 Chrome Trace Flow Event：

- `s`：start；
- `t`：step；
- `f`：finish。

Flow 使用 `id2.global` 标识全局 ID，可连接不同 PID 中的事件。现有代码已经在 ZMQ
传输和 Memory Manager RPC 等路径传播 Flow ID，UI 可以据此绘制跨线程、跨进程箭头。

### 3.6 多进程文件合并

每个进程输出：

```text
<trace_id>.<role>.<pid>.json
```

默认目录为 `function_traces`，可通过下列环境变量修改：

```bash
OMNI_FLOW_FUNCTION_TRACE_DIR=/path/to/function_traces
OMNI_FLOW_FUNCTION_TRACE_MAX_EVENTS=300000
```

`merge_trace_files()` 已支持按 Trace ID 合并各 Role/进程文件，合并结果仍是标准
Chrome Trace JSON。

## 4. WebUI 页面设计

### 4.1 页面入口

在现有导航栏增加：

```text
Chat | Timeline | Request Timeline | Function Trace
```

新增独立页面容器 `pane-function-trace`，避免与统计 Timeline 和 Request Timeline
混用状态。

### 4.2 顶部控制区

建议包含：

- Trace ID 选择或搜索；
- `Refresh`：刷新 Trace 列表；
- `Load`：加载选中的合并 Trace；
- `Upload JSON`：查看用户本地已有的 Chrome Trace；
- `Download`：下载合并后的原始 JSON；
- `Open in Perfetto`：提供外部深度分析入口；
- `Reset Zoom` 和 `Fit Selection`。

第二阶段可增加：

- `Trace next request` 开关；
- 自动生成 Trace ID；
- 在下一次 Chat 请求中注入 `meta.function_trace_id`；
- 请求完成后自动轮询并加载结果。

### 4.3 过滤区

建议支持：

- Role；
- Process；
- Thread；
- Category；
- 函数名/文件名搜索；
- 最小持续时间；
- 是否显示 Flow 箭头；
- 是否隐藏空闲线程。

### 4.4 Timeline 主视图

推荐布局：

```text
┌──────────────────────────────────────────────────────────────┐
│ Time ruler       0 ms       100 ms       200 ms              │
├──────────────────────────────────────────────────────────────┤
│ Entry / pid 101                                             │
│   MainThread     █ graph_call █████                          │
│   executor-0           █ copy_output █                       │
│                         └───────────────→ ZMQ flow           │
├──────────────────────────────────────────────────────────────┤
│ LLM / pid 205                                               │
│   MainThread                              █ receive ███████  │
├──────────────────────────────────────────────────────────────┤
│ Memory Manager / pid 310                                    │
│   worker-0                    █ allocate █                    │
└──────────────────────────────────────────────────────────────┘
```

交互能力：

- 鼠标滚轮或触控板缩放；
- 横向拖动时间窗口；
- 点击 Slice 选中；
- Role、Process、Thread 折叠；
- 双击 Slice 缩放到选中区间；
- Hover 显示函数名和耗时；
- 选中 Flow 端点时突出显示完整链路。

### 4.5 详情面板

点击函数 Slice 后展示：

- 函数全名；
- 文件和源码行号；
- Role、PID、线程名；
- 开始时间、结束时间和持续时间；
- `trace_id/gc_id/session_id`；
- Category；
- 相邻或关联 Flow；
- 可选的父调用、子调用和 self time。

其中父子关系可根据同一线程内 Slice 的时间包含关系在前端构建。Self time 可由函数
持续时间减去直接子 Slice 的区间并集计算。

## 5. 前端实现建议

### 5.1 使用 Canvas，不使用逐事件 DOM

单个 Trace 可能包含数万到 30 万个事件。如果每个 Slice 都创建 DOM 节点，加载、缩放
和拖动都会出现明显卡顿。

建议：

- Canvas 2D 绘制时间轴和 Slice；
- 普通 DOM 绘制控制区和详情面板；
- Web Worker 解析 JSON、构建索引；
- 按 PID/TID 分组并按 `ts` 排序；
- 为每条轨道建立起始时间数组，使用二分查找当前可视事件；
- 只绘制当前时间窗口中的 Slice；
- 将屏幕上不足 1 像素的短事件聚合，避免无效绘制；
- Flow 箭头只绘制当前可见、Hover 或选中的链路。

建议拆分文件：

```text
static/function_trace.js
static/function_trace_worker.js
```

不要继续把完整实现放入已经较大的 `static/app.js`。

### 5.2 数据索引

浏览器加载 Trace 后可构造：

```text
processes: Map<pid, ProcessTrack>
threads:   Map<pid/tid, ThreadTrack>
flows:     Map<globalFlowId, FlowEndpoint[]>
metadata:  Map<pid/tid, name/sortIndex>
```

只需要支持当前 Function Trace 使用的事件类型：

- `X`：函数 Slice；
- `s/t/f`：Flow；
- `M`：元数据。

第一版无需实现完整 Chrome Trace 规范。

### 5.3 Perfetto 兼容入口

轻量内置 Viewer 用于日常查看；复杂 SQL、Critical Path 和高级 Flow 分析仍可交给
Perfetto。页面应保留原始 JSON 下载按钮，并可提供“在 Perfetto 中打开”的操作说明。

不建议第一版直接嵌入完整 Perfetto UI，因为其静态资源、加载协议、iframe 通信和版本
维护成本明显高于轻量 Canvas Viewer。

## 6. WebUI 后端 API

建议在 `omni_flow/deploy/webui/server.py` 增加：

### 6.1 列出 Trace

```http
GET /api/function-traces
```

返回：

```json
{
  "ok": true,
  "traces": [
    {
      "trace_id": "trace-001",
      "roles": ["entry", "llm", "memory_manager"],
      "processes": 3,
      "files": 3,
      "size_bytes": 12345678,
      "modified_at": 1780000000,
      "dropped_events": 0
    }
  ]
}
```

### 6.2 获取合并结果

```http
GET /api/function-traces/{trace_id}
```

服务端按 Trace ID 合并文件后返回 Chrome Trace JSON。大文件应使用流式响应或生成临时
合并文件后发送，避免在 FastAPI 中重复构造多份大对象。

### 6.3 下载

```http
GET /api/function-traces/{trace_id}/download
```

响应头使用附件下载形式，内容保持标准 Chrome Trace JSON。

### 6.4 上传本地 Trace

```http
POST /api/function-traces/upload
```

限制：

- 文件扩展名和 Content-Type；
- 最大文件体积；
- JSON 顶层必须包含 `traceEvents` 数组；
- 上传文件保存到 WebUI 专用临时目录；
- 不允许客户端指定服务端输出路径。

## 7. 文件系统与集群部署

### 7.1 共享文件系统场景

如果 Entry、LLM、Memory Manager 和 WebUI 能看到同一个
`OMNI_FLOW_FUNCTION_TRACE_DIR`，WebUI 可直接扫描目录，并调用现有
`merge_trace_files()`。

这是第一版最简单的部署方式。

### 7.2 非共享文件系统场景

如果各 Role 的 Trace 文件仅存在于本机，需要增加内部控制路由，设计可参照 Timeline
已有的 `/_timeline_dump_` 和 `/_timeline_ctrl_`：

```text
/_function_trace_list_
/_function_trace_dump_
/_function_trace_ctrl_    # 第二阶段可选
```

由 Entry 向各 Role 广播查询，回收相同 Trace ID 的分片，再进行合并。需要限制单次响应
体积；大文件更适合分块传输、压缩或先写共享对象存储，不应把几十到数百 MB JSON
一次放入普通 ZMQ 控制消息。

## 8. 安全约束

Function Trace 包含源码路径、函数名、请求 ID 和服务拓扑信息，不能视为普通公开静态
资源。

必须满足：

1. Trace 根目录由服务端配置，例如 `OMNI_WEBUI_FUNCTION_TRACE_DIR`；
2. API 只接受经过 `_safe_name()` 约束的 Trace ID；
3. 解析后的文件路径必须仍位于配置根目录内；
4. 禁止 API 接受任意绝对路径；
5. 禁止目录穿越和符号链接逃逸；
6. 上传文件设置大小上限；
7. 生产环境应由外层网关提供认证和访问控制；
8. Trace 下载接口应避免缓存敏感结果；
9. 对远程 URL 模式继续复用 WebUI 已有的 Proxy Host Allowlist。

## 9. 采集生命周期与并发限制

当前每个进程只有一个全局 `_active` Recorder，同时只支持一个 active trace。当新的
Trace ID 到达时，旧 Recorder 会停止并导出，再切换到新 Trace。

因此 UI 必须：

- 明确标注“每个进程只支持一个活动 Function Trace”；
- 禁止同一 WebUI 同时启动多个追踪任务；
- 显示当前 Trace ID、目标请求和状态；
- 对多用户同时操作进行服务端互斥，而不只依赖浏览器按钮状态；
- 设置采集超时和最大事件数；
- 请求异常或浏览器断开后仍能回收 Recorder。

第一版建议只提供已有文件的只读查看，不直接提供集群级 start/stop。

## 10. 性能影响与数据解释

Function Trace 对被测程序存在显著扰动：

1. `sys.setprofile` 会拦截每个 Python `call/return`；
2. `ContextVar` 只控制事件是否写入，不能避免其他并发请求触发 profiler callback；
3. Recorder 使用 Python List 保存大量字典事件，会增加 CPU 和内存开销；
4. 当前 `snapshot()` 会复制并重新序列化不断增长的完整事件列表；
5. Entry worker 和 Memory Manager 的频繁快照可能污染 RPC、ZMQ、TTFT 和 TPOT；
6. 默认最多 30 万事件，达到上限后会增加 `dropped_events`。

已有分析曾观察到开启 Function Trace 后 TTFT、TPOT 和总时延显著放大。因此页面必须
固定展示以下提示：

> Function Trace 用于分析函数调用关系、线程迁移和相对等待，不代表关闭追踪后的真实
> TTFT、TPOT、吞吐或线上延迟。绝对性能数据应在关闭 Function Trace 后重新测试。

还应在页面显示 `dropped_events`；非零时提示 Trace 不完整。

## 11. Tracing 侧建议优化

UI 集成不要求立即修改 Trace 事件格式，但建议在开放一键采集前完成：

### 11.1 降低 Snapshot 开销

优先选择：

- 请求结束时统一导出；或
- 增量写 chunk，停止时生成索引/合并；或
- 限制中间 snapshot 的频率。

避免每次入站处理都完整复制和 JSON dump 全部历史事件。

### 11.2 明确完成状态

增加 Trace manifest：

```json
{
  "trace_id": "trace-001",
  "state": "complete",
  "expected_roles": ["entry", "llm", "memory_manager"],
  "completed_roles": ["entry", "llm", "memory_manager"],
  "files": [],
  "dropped_events": 0
}
```

否则 WebUI 很难判断“文件暂未刷新”还是“某个 Role 没有参与 Trace”。

### 11.3 时钟对齐说明

函数 Slice 用单调时钟加进程启动时计算的 wall-clock offset，Flow 端点使用 wall
clock。跨机器部署时仍依赖机器间时钟同步。UI 应提示跨主机 Flow 的时间位置可能受到
NTP/PTP 偏差影响。

## 12. 分阶段实施方案

### Phase 1：只读 Viewer

- 新增 Function Trace Tab；
- 扫描共享 Trace 目录；
- 按 Trace ID 合并；
- Canvas Timeline；
- 线程折叠、缩放、拖动、搜索和详情；
- Flow 箭头；
- 原始 JSON 下载；
- 性能扰动和 dropped events 提示。

该阶段不修改运行中 Role 的控制协议，风险最低。

### Phase 2：Chat 一键追踪下一请求

- WebUI 生成 Trace ID；
- Chat 请求注入 `meta.function_trace_id`；
- 请求结束后轮询 Trace manifest；
- 自动加载完整结果；
- 增加服务端单活互斥和超时；
- 优化 snapshot，避免严重污染被测路径。

### Phase 3：分布式回收和高级分析

- 非共享文件系统下从各 Role 回收 Trace；
- 压缩、分块和大文件流式传输；
- 父子调用树和 self time；
- Top functions / Top self time；
- Critical path 辅助分析；
- 与 Request Timeline 按 `gc_id/trace_id` 相互跳转；
- 可选关联 Torch Profiler GPU/Operator Trace。

## 13. 验收标准

Phase 1 至少满足：

1. 能列出同一 Trace ID 的多个 Role/PID 文件；
2. 能在一个时间轴正确显示全部进程和线程；
3. Slice 的时间、持续时间、函数名、文件和行号正确；
4. ZMQ/MM Flow 能连接对应端点；
5. 10 万事件下可以流畅缩放和横向拖动；
6. 不将全部 Slice 创建为 DOM 节点；
7. 能按 Role、线程、函数名和最小耗时过滤；
8. 能下载符合 Chrome Trace 格式的合并 JSON；
9. `dropped_events > 0` 时有明确警告；
10. API 不允许读取配置目录以外的任意文件；
11. 页面明确提示 Function Trace 的测量扰动；
12. 不影响现有 Chat、Timeline 和 Request Timeline 页面。

## 14. 最终建议

优先实现 Phase 1 的只读 Viewer，复用现有 Chrome Trace JSON 和文件合并逻辑，不修改
当前事件协议。前端采用 Canvas + Web Worker，避免大规模 DOM。确认 Viewer 的数据组织
和交互稳定后，再开放 Chat 一键采集。

在一键采集上线前，应优先降低频繁 `snapshot()` 的全量 JSON 序列化开销，并为 Trace
增加明确的完成状态。否则 UI 虽然能够展示结果，但用户容易把追踪器造成的延迟放大误判
为系统本身的真实性能瓶颈。

## 15. 实施记录

### 2026-08-05：Phase 1 只读 Viewer

已完成：

- WebUI 新增 `Function Trace` Tab；
- 新增 Trace 列表及按 Trace ID 合并/下载 API；
- Trace 根目录固定由服务端环境变量配置，阻止任意路径读取和符号链接越界；
- 已合并文件不会被再次当作单进程分片导入；
- 使用 Web Worker 解析 Chrome Trace JSON；
- 使用 Canvas 绘制 Role/Process/Thread 轨道、函数 Slice 和跨进程 Flow；
- 支持时间轴缩放、横向拖动、轨道折叠、Role/线程/函数/最小耗时过滤；
- 支持 Slice 和 Flow 详情、原始合并 JSON 下载；
- 显示 `dropped_events` 和追踪扰动警告；
- 增加后端 API 单元测试，覆盖列表、合并、下载、非法 ID 和符号链接越界。

暂未实现：

- Chat 一键追踪下一请求；
- 非共享文件系统下从各 Role 远程回收分片；
- Trace manifest/完成状态；
- 增量 Snapshot；
- 与 Request Timeline、Torch Profiler 的关联跳转。

### 2026-08-05：Capture next request

已在 Function Trace 页面工具栏增加一次性 Capture 开关。开关通过 WebUI 服务端代理
调用 Entry 的 `POST /function-trace/capture` 控制接口，在 Entry 进程内原子保存
`webui-<timestamp>-<random>` Trace ID。下一条到达 Entry 的请求（包括 client 直接调用
`http://127.0.0.1:8181/request`）会在进入 `graph_call_with_cancel` 前获得
`meta.function_trace_id`，随后 Entry 立即清除武装状态，避免追踪后续请求。浏览器不再
负责向 Chat 请求注入 Trace ID。

Tracing 核心与 WebUI 的默认目录已统一为仓库根目录下的 `function_traces`；WebUI
`start.sh` 也会将 `OMNI_FLOW_FUNCTION_TRACE_DIR` 和
`OMNI_WEBUI_FUNCTION_TRACE_DIR` 导出为同一个绝对目录。各 Omni-Flow Role 仍需在启动
时获取相同代码和目录；不再需要配置启用参数。`OMNI_FLOW_FUNCTION_TRACE=off` 仅保留为
紧急禁用开关。
