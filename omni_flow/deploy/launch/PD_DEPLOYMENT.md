# PD 服务的配置与启动

PD 使用普通的 `serve → launch → LlmBackend → SglangStartup/EngineAdapter`
链路。运行能力不依赖 CI、DeepSeek 启动脚本或模型名称。Graph 定义 P/D 的
计算边界和共享 GlobalParameter；资源文件定义物理放置；应用配置定义计算并行度。

## 参数归属

| 层 | 用户配置 | 框架负责 |
| --- | --- | --- |
| Graph / 模型适配 | P/D 调用、输入输出语义、共享 KV/history schema、数值约束 | 原生 graph call、取消、发布完成回执及资源物理排空 |
| `resource.yaml` / launch | 每副本 `accelerator`、`nodes`、`replicas`，placement strategy、节点标签、MM 容量/传输配置 | PG/bundle 切片、物理 GPU 可见性、每节点 MM、master 地址/端口、节点 rank/world size |
| `backend_params` / SGLang | `tensor_parallel_size`、`pp_size`、`attn_dp_size`、CP/DCP、KV page/capacity、attention/graph backend | 从 launch 派生 `nnodes`、`node_rank`、`dist_init_addr`，验证完整本地 DP 域，建立 frontend/RPC/输出端点 |
| LLM/Control/Data Flow 共享层 | 并发与缓存容量、是否声明 history/session hold、Redis namespace | 本地准入索引到全局 DP 标签的映射；KV/history 复用 GlobalParameter 生命周期；原生异步 MM IO 与最终发布回执校验 |

应用配置通常不需要填写 `nnodes`、`node_rank`、`dist_init_addr`。
`nnodes` 缺省时采用 launch 实际分配的节点数；显式填写但与资源分配不符会报错。
rank 和 rendezvous 始终使用 launch 分配的值，不能让各节点分别连接静态 localhost。
TP/PP/attention-DP 是计算语义，仍由用户明确声明，不从物理 GPU 数量猜测。

对应实现：[`worker.py`](worker.py)、
[`SglangStartup`](../../compute_flow/llm/backends/sglang/initialization.py)、
[`EngineAdapter`](../../compute_flow/llm/backends/sglang/engine.py)、
[`LlmBackend`](../../compute_flow/llm/llm_backend.py)。

## 双机 2P1D，单个 D 的 attention-DP2 跨机

每台机器提供两张 GPU；P、D 两个资源组选择同一组机器，各自使用 `STRICT_SPREAD`。

| 阶段 | replicas | accelerator / 副本 | nodes / 副本 | TP | PP | attention-DP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| P | 2 | 1 | 1 | 1 | 1 | 1 |
| D | 1 | 2 | 2 | 2 | 1 | 2 |

launch 给每台机器分配一个单卡 P 和一个 D rank。D 仍是一个跨机计算组；
两个节点各有本地 frontend，分别服务自己的全局 DP 域。模型 forward 保留跨机
计算通信，局部资源控制 RPC 只在实际拥有该 frontend 的节点内达成完成协议。

当前保留每台机器两个 MM、双机共四个 MM：P、D 资源组在各自节点分别拥有一个 MM。
预算按**同一物理主机上的 MM 总和**核算。
这与启动两个互相独立、各自完整的 D 副本不同。

当前多 MM 部署要求每个请求的 TP/CP/PP 资源域完整地归一个 MM 管理。
新的节点 frontend 路径支持 PP=1 且每个 attention-DP 域完全位于一个节点；
跨节点拆分同一请求域或跨机 PP 不在该能力范围内，启动时明确拒绝。
单节点既有 PP stage RPC 路径另行保留，不能据此声称跨机 PP 已验收。

## 常用配置

| 配置 | 含义 |
| --- | --- |
| `page_size` | KV 的逻辑 token 页大小；消费 worker 实际解析/注册的几何，不把 token ID 或客户端页数量当作页大小。不同布局仍须满足原生布局/转换契约 |
| `max_total_tokens` | KV 容量声明；按 backend 实际解析的每域容量和各 MM 冷层比例核算总内存 |
| `max_running_requests` | engine 并发限制；区分 engine 全局并行度、每域 scheduler 容量与 Role 本地准入宽度 |
| `global_params_namespace`、资源 schema/revision | P/D 共享逻辑资源的身份；KV 和 history 共用生命周期权威，schema 只描述各自内容/布局 |
| `cpu_capacity_gb`、冷层 ratio、`native_max_host_gb` | 分别核算 Tmp 与全局缓存/权重 host 预算，不能只看单 MM |
| `transfer_engine_chunk_size_limit_gb` | 传输注册/分块边界，与 KV page size、请求大小不同；根据机器实际 MR 验证选择 |
| `MC_GID_INDEX`、节点标签和网络接口环境 | 节点/网络部署属性，不是模型开关 |
| CUDA graph / attention backend | 计算后端能力；以实际引擎支持和数值回归为准，不能由 CI 强行绕过限制 |

## 启动方式

先按集群部署方式启动 Ray，并保证各节点使用一致的认证模式。需要 token 时使用
可读凭据文件配置 `RAY_AUTH_TOKEN_PATH`；不依赖不同用户 HOME 恰好有相同文件。
镜像内默认使用安装环境的 `python`；需要覆盖 worker 解释器时可传
`OMNI_FLOW_LLM_PYTHON`，不在配置中绑定开发机虚拟环境路径。

连接已有 Ray/Redis，直接启动真实服务：

```bash
python -m omni_flow.deploy.launch.cli serve \
  --graph-config /path/to/graph_pd.py \
  --resource-config /path/to/resource.yaml \
  --config-path /path/to/config.yaml \
  --ray-address "$RAY_HEAD_ADDRESS" \
  --redis-host "$REDIS_HOST" --redis-port "$REDIS_PORT" \
  --no-daemon
```

使用默认 daemon 模式时省略 `--no-daemon`。Redis service/bootstrap/sentinel 参数见
`serve --help`；它们是部署基础设施选项，PD 不另建 Redis 管理流程。

HTTP Entry 的监听地址由 `OMNI_FLOW_ENTRY_HOST` / `OMNI_FLOW_ENTRY_PORT` 决定。
`0.0.0.0` 只表示监听其所在机器，不会在 Ray head 建立代理。跨机放置时客户端应访问
实际 Entry 所在节点，或使用部署方的固定入口/LB；需要固定节点时通过资源组标签声明
物理放置。验收脚本可从当前 owned actor 的实际位置解析单副本入口，并将地址写入
运行状态供全部客户端复用；这不是新的运行时服务发现或路由权威。

DeepSeek 的 `run_pd.sh` 是该入口的配置/运维封装。其他模型只需提供自身 Graph、
配置和资源声明，满足上述原生接口契约后自动使用相同共享运行路径。

## 部署能力与验收工具

OmniFlow 决定部署放置，绑定原生 frontend，声明实际业务回调的执行范围，
并处理 MM 注册与完成回执。SGLang 根据实际 worker 拓扑核验本地 DP 域，
持有 scheduler socket、DP 路由和控制 collective，并将执行范围交给回调桥接。
节点本地入口与 PP stage RPC 各自拥有入口，两种入口同时配置时启动报错。
单节点沿用原有 SGLang 入口协议，跨机节点本地入口使用协议 v2。

`omni_flow/ci/pd` 仅负责观察就绪、原生所有权排空、物理放置与 sealed manifest，
不是服务运行依赖，也不实现另一套调度、缓存或生命周期。正式性能与带诊断采集的
运行分别记账；当前跨机 CI 开启传输取证，不能直接把其耗时当作关闭探针的生产性能。

本轮配套 SGLang 节点 frontend/RPC 改动尚未合并到 master。
新跨机能力目前必须使用匹配的 SGLang 源码；Docker 默认仍为 master，不能在合并前
声称默认镜像已经支持此能力。四卡模型 CI 与完整镜像构建按各自证据验收。

## PD 传输完整性验收

跨机 PD 的正确性验收在所有 MM 启动前设置 `OMNI_FLOW_VERIFY_REMOTE_BYTES=1`，并覆盖实际发生的冷传输、缓存重用及取消后的物理释放。发送端在原读租约内计算每个注册区间的 BLAKE3。接收端在 DMA 完成后回读目标区域，并在确认完成以前要求摘要和字节范围一致。经过 Host staging 的复制核对最终落地。跨布局重排将实际目标与 Host 参考实现逐字节对照，只比较声明布局覆盖的逻辑字节。检查失败的批次不发布目标。

严格运行要保存物理传输、内容校验和发布的结构化回执，以及已注册布局。发生跨布局重排时还要保存参考布局校验回执。用无校验读回的独立运行记录性能数据。
