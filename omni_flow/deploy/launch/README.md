# Omni-flow `launch` 使用文档

## 一、模块文件结构

```
launch/
├── __init__.py            # 公共 API 导出（launch / ResourceConfig / Role）
├── config.py              # 配置模型、YAML 解析（v2 schema）、PG 形状与卡切片推算
├── worker.py              # Ray Worker 管理与统一加速卡可见性/清理工具
├── launch.py              # 核心启动逻辑（PG 创建、MM Actor、角色启动、监控）
├── node_agent.py          # Ray-free 每节点代理、健康检查与 /drain 端点、子进程隔离
├── cluster_reconciler.py  # Leader 侧集群状态对账、ratio_auto 扩缩与故障驱逐
├── resource_conversion.py # 动态角色转换执行器（drain → quiet → teardown → launch → commit）
├── role_runner.py         # Ray-free 角色子进程启动器与就绪上报
├── mm_runner.py           # Ray-free Memory Manager 子进程启动器
├── process_fence.py       # 进程组隔离与原生物理排空栅栏
├── shell_role.py          # 外部脚本型角色托管封装
├── kv_barrier_planner.py  # 共卡部署下的 KV-pool 显存评估同步屏障规划
├── log_relay.py           # 多节点日志汇总与转发
├── ray_env_guard.py       # ray.init() 期间临时剔除 LD_PRELOAD/PYTHONPATH 阻塞项
├── ray_startup_env.py     # Ray 启动环境隔离与鉴权变量准备
├── daemon.py              # 后台守护进程管理
├── cli.py                 # Click 命令行接口
└── start.sh               # 一键脚本（起 Redis、清旧进程、调 serve）
```

> 资源配置 schema 的完整字段定义、推导规则与 v1→v2 迁移说明见同目录 [`SCHEMA_V2.md`](./SCHEMA_V2.md)。

PD 的实际服务启动、资源与 engine 参数归属、双机 attention-DP 放置及当前能力边界见
[`PD_DEPLOYMENT.md`](./PD_DEPLOYMENT.md)。

---

## 二、核心设计

理解以下三点，能快速看懂整个模块"为什么这么设计"。

### 2.1 以单副本为资源单元 → resource group 是弹性管理边界

资源声明的最小单元是**单个副本**：`role.resource` 只描述一个副本的形状（几卡 `accelerator`、跨几机 `nodes`），副本之间同构。集群整体形状（PG 几个 bundle、每 bundle 几卡）和物理卡号都由框架从这些副本声明**反推**出来（`config._compute_group_layout`），不需要用户手写。

Ray 以 **resource group 为粒度**管理资源——一个 group 对应一个 placement group。正因为副本同构、卡号自动切片，**在单个 resource group 内就能对副本做动态扩缩容**：扩容只是在该 group 的 PG 上多切几个同构副本，缩容回收对应 bundle，弹性被收敛在 group 内部、不影响其他 group。

> 这套"单副本为单元"的建模正是为了让单 group 内的扩缩容成为平凡操作——改 `resource.replicas` 即可，无需重算全局卡号。

### 2.2 `layer` 抽象 → 物理卡资源复用

`layer` 用一个整数表达"多个 role 叠在同一组物理卡上"的语义，把 TP / 共卡推理 / PD 分离 / KV-offload 等场景统一起来：

- `layer: 0` —— 占物理配额，决定 PG 形状（`num_gpus` 真实申请）。
- `layer ≥ 1` —— 共卡叠层，**不申请额外卡**（对 Ray 声明 `num_gpus=0`，GPU 可见性靠注入 `CUDA_VISIBLE_DEVICES` 控制）。

关键点是把 **Ray 的资源簿记**与**实际物理占用**显式解耦：layer≥1 的 actor 落到 layer 0 已申请的 bundle 上复用其物理卡，Ray 配额按 0 算。这是资源复用得以成立的载体（与 vLLM/SGLang 的共卡做法一致）。落点规则（整 bundle 模式 / 子集 round-robin 模式）详见 [`SCHEMA_V2.md §4.2`](./SCHEMA_V2.md)。

### 2.3 launch order + KV barrier → 共卡下"先占满显存、再评估 KV 余量、最后对外服务"

共卡部署引入一个时序正确性问题：负责 KV cache 的角色要评估"还能给 KV cache 留多少显存"时，必须**先等同卡上的其他角色都启动、把各自权重/显存占满**，再去 `mem_get_info()` 读剩余 HBM。否则先读的角色看到虚高的空闲显存，会超分配 KV pool，等其他角色加载完就 OOM。

两段配合解决它：

1. **launch order**（`launch.py`）：保证共卡的其他角色都被拉起、进入加载流程（显存开始被占用）；MM 先于 Role、所有 actor 就绪后才挂监控，都是这条时序链的一环。
2. **KV barrier**（`kv_barrier_planner.py`）：把"所有成员都已加载完权重、显存已落定"这个时刻**同步对齐**。只有越过 barrier 后，负责 KV cache 的角色才去评估剩余容量并对外提供服务。

> barrier 的 `expected` 计数会算上 sglang 每个 TP rank 的 spawn 子进程各 INCR 一次，名字带 `epoch` 防重启残留——都是为了把"显存已占满"这个同步点判得准。详见 [第十章](#十kv-pool-同步屏障共卡部署)。

---

## 三、资源配置 YAML 格式（v2）

v2 的核心理念：**用户只声明意图，框架反推物理卡分配**。不再手写 `accelerator_cards`/`num_nodes`/`accelerators_per_node`，而是在每个 role 的 `resource` 字段里声明 `replicas`/`accelerator`/`nodes`/`cpu`/`layer`，由 launch 层自动推算 PG 形状并切片到物理卡。

> 出现任何 v1 字段（`num_nodes`、`accelerators_per_node`、`cpus_per_node`、`group_replicas`、`roles[].replicas`、`roles[].resources`（复数）、`roles[].placement`）会在解析时**直接报错并给出迁移提示**，不做静默兼容。所有配置模型均启用 `extra='forbid'`，未知字段和拼写错误也会直接报错，而不会静默退回默认值。

### 最简示例（单组单角色，单机 TP=8）

```yaml
resources:
  resource_groups:
    - name: llm_group
      memory_manager:
        hbm_capacity_gb: [4, 4, 4, 4, 4, 4, 4, 4]
        cpu_capacity_gb: 8
      roles:
        - name: llm
          role_class: omni_flow.compute_flow.llm.SglangBackend
          resource:
            replicas: 1
            accelerator: 8     # 单副本 8 卡 → PG: acc_per_node=8, num_nodes=1
```

**推导**：layer 0 → `acc_total=8, acc_per_node=8, num_nodes=1`。llm 拿 bundle-0 全部 8 卡，`CUDA_VISIBLE_DEVICES=0,1,...,7`。

### 8 卡机 4 副本 TP=2

```yaml
resources:
  resource_groups:
    - name: llm_group
      memory_manager:
        hbm_capacity_gb: [4, 4, 4, 4, 4, 4, 4, 4]
        cpu_capacity_gb: 8
      roles:
        - name: llm
          role_class: omni_flow.compute_flow.llm.SglangBackend
          resource:
            replicas: 4
            accelerator: 2     # 每副本 2 卡 → PG: acc_per_node=2, num_nodes=4
```

**推导**：`acc_total=8, acc_per_node=2, num_nodes=4`。4 个副本各拿一个 bundle×2 卡。

### 共卡部署示例（多 role 用 `layer` 叠在同一组卡上）

`layer` 表达"多个 role 共享同一组物理卡"：`layer: 0` 决定 PG 形状（占物理配额），`layer ≥ 1` 是共卡叠层（`num_gpus=0`，不申请额外卡）。

```yaml
resources:
  resource_groups:
    - name: flux_group
      memory_manager:
        hbm_capacity_gb: [4]
        cpu_capacity_gb: 8
      roles:
        # 第 0 层：占第 0 张卡，决定 PG 形状（acc_per_node=1, num_nodes=1）
        - name: text_encoder
          role_class: omni_flow.compute_flow.encoder.text_encoder.role.BatchedTextEncoderRole
          resource:
            replicas: 1
            accelerator: 1
            layer: 0
        # 第 1 层：与 text_encoder 共用同一张卡（独立进程，整数 accelerator）
        - name: diffusion
          role_class: omni_flow.compute_flow.DiffusionSglangBackend
          resource:
            replicas: 1
            accelerator: 1
            layer: 1
        # 第 2 层：再叠一层，仍共用第 0 张卡
        - name: decoder
          role_class: omni_flow.compute_flow.DecoderBackend
          resource:
            replicas: 1
            accelerator: 1
            layer: 2
        # CPU-only 角色：落 bundle-0，不参与 layer/GPU 配额
        - name: entry
          role_class: omni_flow.compute_flow.Entry
          resource:
            replicas: 1
            cpu: 2
```

### PD 分离 + KV-offload 共卡（小数 accelerator）

`layer ≥ 1` 的 role 允许 `accelerator < 1`（小数），表示从已有物理卡上"再叠一层"轻量进程，不向 PG 申请额外配额。

```yaml
roles:
  - name: prefill
    role_class: omni_flow.compute_flow.PrefillBackend
    resource: { replicas: 1, accelerator: 1, layer: 0 }   # 拿 bundle-0
  - name: decode
    role_class: omni_flow.compute_flow.DecodeBackend
    resource: { replicas: 1, accelerator: 1, layer: 0 }   # 同 layer 0，拿 bundle-1（横向铺开）
  - name: kv_offload
    role_class: omni_flow.compute_flow.KvOffload
    resource: { replicas: 2, accelerator: 0.5, layer: 1 }  # 2 副本分别与 prefill/decode 共卡
```

**推导**：layer 0 → `acc_total=2`（prefill/decode 各占 1 卡）；layer 1 → `2 × 0.5 = 1.0`，2 个副本 round-robin 分别和 prefill、decode 共卡。

### 双节点 TP=16（单副本跨机）

```yaml
roles:
  - name: llm
    role_class: omni_flow.compute_flow.llm.SglangBackend
    resource:
      replicas: 1
      accelerator: 16
      nodes: 2          # 单副本跨 2 节点 → 每节点 16/2=8 卡
```

**推导**：`acc_total=16, acc_per_node=8, num_nodes=2`。该 replica 的两个 actor 分别落 bundle-0 / bundle-1，每个看到 8 张卡，`OMNI_FLOW_NODE_RANK=0/1`、`OMNI_FLOW_NODE_WORLD_SIZE=2`。

### 多资源组（节点标签 / 调度策略）

```yaml
resources:
  resource_groups:
    - name: group_a
      min_group_count: 2              # 启动 2 份独立实例；必须 >= 1，默认 1
      accelerator_kind: GPU          # GPU / NPU / TPU
      accelerator_type: A100         # 可选，Ray 节点 ray.io/accelerator-type 标签过滤
      placement_strategy: STRICT_SPREAD  # 可选，覆盖默认策略；硬保证每 bundle 落独立物理节点
      label_selector:                # 可选，bundle 节点标签选择器（更细粒度优先调度）
        region: sh
        driver: "575"
      memory_manager:
        hbm_capacity_gb: [40, 40, 40, 40, 40, 40, 40, 40]
        cpu_capacity_gb: 32
        global_params_cpu_radio: 0.0
        global_params_ssd_radio: 0.0
        disaggregation_ib_device: "mlx5_0"   # InfiniBand 设备（PD 分离 KV 传输）
        transfer_engine_chunk_size_limit_gb: 8
        log_level: INFO                       # DEBUG/INFO/WARNING/ERROR/CRITICAL
      roles:
        - name: llm
          role_class: omni_flow.compute_flow.llm.SglangBackend
          resource:
            replicas: 2
            accelerator: 16
            nodes: 2
```

### 资源组多实例 `min_group_count`

`min_group_count` 表示一个 resource group 同时启动的**独立实例数**，默认 `1`，必须为正整数。每个实例都有独立的 placement group、MM、Role Actor、Monitor 和 KV barrier epoch；Ray Named Actor/MM 名称也包含实例序号，实例间不会共享屏障计数或生命周期。

资源需求按实例数线性放大：自动模式的 CLI 等待会把每实例的加速卡和 `cpu_per_bundle` 总和乘以 `min_group_count`，并基于 `ray.available_resources()` 判断当前空闲资源，而非只看集群总容量。`launch()` 则逐实例创建 PG，并在每次创建前执行当前可用资源、bundle 形状及调度策略预检。`STRICT_SPREAD` 要求每个 bundle 有独立合格节点；软 `SPREAD`/`PACK` 允许同机多 bundle，但仍会检查每个 bundle 能完整装入单节点。

```yaml
resources:
  resource_groups:
    - name: llm_group
      min_group_count: 2
      roles:
        - name: llm
          resource: { replicas: 1, accelerator: 8 }
```

以上配置需要当前至少有 16 张空闲加速卡，并返回两份 `llm` worker group/actor 集合。

### CPU 按 bundle 精确申请

`resource.cpu` 按每个 Actor 的实际 bundle 落点累加，生成 `_layout.cpu_per_bundle`。CPU-only Role 默认落在 bundle 0，不会把 CPU 重复申请到所有 bundle；加速卡 Role 声明的 CPU 也不会被遗漏。每个 bundle 至少保留 1 CPU 供探测任务、MM Actor 等控制面任务调度。

### 调度策略 `placement_strategy`

group 级可选字段，取值 ∈ `{PACK, SPREAD, STRICT_PACK, STRICT_SPREAD}`（大小写不敏感）。不填时按 layout 自动推断：

| 场景 | 默认策略 | 含义 |
|---|---|---|
| 纯 CPU（`acc_per_node == 0`） | `SPREAD` | 提高容错 |
| GPU 单 bundle（`num_nodes == 1`） | `PACK` | 单机，无需分散 |
| GPU 多 bundle（`num_nodes > 1`） | `SPREAD`（软） | 能跨机就跨机；机器不足回退同机**不报错** |

> 生产跨机要硬保证"每 bundle 一台独立机"，显式写 `placement_strategy: STRICT_SPREAD`（机器不足则调度失败而非回退同机）。

### 顶层 `resources.ray`（Ray 集群与启动参数）

与 `resource_groups` 平级的可选顶层段，收敛 Ray 初始化和各类启动等待超时。**所有字段都有框架默认值，不写这段也能直接运行**；只在需要覆盖时按需填写——不再通过环境变量传递。

```yaml
resources:
  ray:
    address: null                        # Ray head 地址；null=先试连本地已有集群，失败再单机启动
    local_num_cpus: 8                    # 单机启动时给 ray.init 的 num_cpus（null=Ray 自动探测）
    # 高级运维覆盖；一般模型无需设置，框架默认 2 GiB。
    object_store_memory_bytes: 2147483648
    connect_existing: true               # 未指定 address 时是否先尝试连已有本地集群
    mm_actor_start_timeout_seconds: 180  # MemoryManagerActor ping 就绪等待超时
    mm_info_timeout_seconds: 130         # MM 子进程回写 port/ipc_path 的等待超时（≥11）
    worker_ready_timeout_seconds: 300    # worker __init__（含模型加载）就绪等待超时
  resource_groups:
    - name: llm_group
      ...
```

| 字段 | 默认 | 说明 |
|---|---|---|
| `address` | `null` | 显式 Ray head 地址。CLI `--ray-address` 优先级更高，会覆盖此值 |
| `local_num_cpus` | `null` | 单机启动时限制 `ray.init(num_cpus=...)`。**限制它会同步压低 raylet 的 `--maximum_startup_concurrency` / `--num_prestart_python_workers`**，避免 venv 在 NFS 上时一次 fork 几百个 worker 冷启 import 把节点打挂。`null`=Ray 自动探测 |
| `object_store_memory_bytes` | `2147483648` | 本地新建 Ray（包括 `--ray-address local`）的 plasma object store 大小。它是高级部署覆盖，不是模型参数；普通 example 使用框架的 2 GiB 上限。`omni-flow start` 创建 head/worker 时采用同一默认值，运维可用 Ray 的 `--object-store-memory` 显式覆盖。连接既有/远端集群时不传该参数 |
| `connect_existing` | `true` | 未指定 `address` 时先试 `ray.init(address="auto")`，失败再单机启动 |
| `mm_actor_start_timeout_seconds` | `180` | NPU+NFS 首次 import `torch_npu`/sglang 慢时调大 |
| `mm_info_timeout_seconds` | `130` | 外层 `ray.get` 比 MM 内部轮询多 10s 余量，故下限 `11` |
| `worker_ready_timeout_seconds` | `300` | NPU+NFS 首次加载模型可能数分钟，示例默认放宽到 `1800` |

> 这些参数只从 `resources.ray` 读取，不提供旧环境变量回退。CLI（前台）与 daemon（后台）两条路径共用同一 `initialize_ray()` 入口，都包 `ray_env_guard` 并使用相同的本地资源策略。

---

## 四、Python API

### 直接调用 `launch()`

```python
from omni_flow.deploy.launch import launch

result = launch(
    graph_config="path/to/graph.yaml",
    resource_config="path/to/resource.yaml",
    redis_host="127.0.0.1",
    redis_port=6379,
    redis_db=0,
    redis_password=None,
    resource_group_name=None,  # 不指定则启动所有资源组
)

# result 结构：
# {
#   'roles': {
#     'llm': {
#       'worker_groups': [RayWorkerGroup, ...],
#       'actors':        [ray_actor_handle, ...]
#     }
#   },
#   'monitors': [GroupRestartMonitor, ...],
#   'mm_actors': [ray_actor_handle, ...],
#   'placement_groups': [placement_group, ...],
# }
```

`launch()` 是事务式入口：任一 PG、MM、Role 创建或就绪等待失败时，会按 `Monitor → Role → MM → PG` 的顺序回收已经创建的资源，再把原异常抛给调用方。正常退出时调用同一个清理入口：

```python
from omni_flow.deploy.launch.launch import shutdown_launch_result

result = None
try:
    result = launch(...)
finally:
    shutdown_launch_result(result)
```

清理先停止 Monitor，合并初始和重启后的 Actor handles。每个节点先由共享 Rust process fence 捕获部署 token 对应的原进程 pidfd，再提交 Ray 终止并等待原进程及线程全部退出；主线程 zombie 不代表物理完成。Role 排空后才终止 MM，所有节点确认退出后才删除 PG。失败保留原 fence，重试仍观察同一组句柄；MM 不再保留独立 Python TERM/KILL/wait 编排。

### 直接启动指定资源组（跳过资源等待）

```python
result = launch(
    graph_config="graph.yaml",
    resource_config="resource.yaml",
    resource_group_name="llm_group",   # 直接模式
)
```

### 仅解析配置（不启动）

```python
from omni_flow.deploy.launch.config import parse_resource_config

config = parse_resource_config("resource.yaml")
groups = config['resources']['resource_groups']
for g in groups:
    # 每个 group 已注入 _layout（PG 形状 + 各 role 的 bundle 切片）
    layout = g['_layout']
    print(g['name'], layout['acc_per_node'], layout['num_nodes'])
```

---

## 五、CLI 命令

### 启动服务（daemon 模式，默认）

```bash
omni-flow serve \
  --graph-config graph.yaml \
  --resource-config resource.yaml \
  --redis-host 127.0.0.1 \
  --redis-port 6379
```

启动后进程后台常驻，daemon 主日志写入 `/tmp/omni-flow-v2/user-<uid>/omni-flow-daemon.log`，各 Role Actor 独立日志写入 `/tmp/omni-flow/user-<uid>/roles/<role>_replica<N>_rank<N>.log`。

`launch_kwargs` 可能包含 Redis 密码，因此 daemon 父进程会将其写入权限为 `0600` 的临时 JSON 文件，只通过 `OMNI_FLOW_LAUNCH_KWARGS_FILE` 把文件路径交给子进程；子进程读取后立即删除。参数内容不会放进 daemon 命令行，也不提供明文环境变量兼容路径。

### 前台运行（调试用）

```bash
omni-flow serve \
  --graph-config graph.yaml \
  --resource-config resource.yaml \
  --no-daemon
```

### 直接模式（跳过资源等待，指定资源组）

```bash
omni-flow serve \
  --graph-config graph.yaml \
  --resource-config resource.yaml \
  --resource-group llm_group
```

### 自动模式等待超时设置

```bash
omni-flow serve \
  --graph-config graph.yaml \
  --resource-config resource.yaml \
  --wait-timeout 1200     # 等待最多 1200s（默认 600s）
```

### 查看状态

```bash
omni-flow status
```

输出 daemon PID、日志路径、Ray 集群节点信息。

### 关闭服务

```bash
omni-flow shutdown
```

向 daemon 发送 SIGTERM。daemon 先调用统一的 `shutdown_launch_result()` 做事务式资源清理；调用端最多等待 30 秒，超时后再 SIGKILL。

### Ray 集群管理（直接透传到 ray CLI）

```bash
omni-flow start --head --num-gpus=8 --port=6379
omni-flow stop
```

---

## 六、Daemon 编程接口

```python
from omni_flow.deploy.launch.daemon import (
    start_daemon, stop_daemon, find_daemon_processes, get_daemon_status
)

# 启动
pid = start_daemon(
    graph_config="graph.yaml",
    resource_config="resource.yaml",
    launch_kwargs={
        "redis_host": "127.0.0.1",
        "redis_port": 6379,
        "resource_group_name": None,
    }
)

# 查询
status = get_daemon_status()
# {'running': True, 'count': 1, 'pids': [12345], 'log_file': '/tmp/...'}

# 停止
n = stop_daemon(timeout=5.0)   # 返回已停止的进程数
```

---

## 七、自定义角色类

角色类继承自 `Role`（实际为 `omni_flow.control_flow.roles.role.RoleImpl`，由本模块 `__init__.py` 导出为 `Role`），通过 `role_class` 字段指定全路径。不指定 `role_class` 时默认使用基类 `Role`。部署只使用 Rust 控制流，启动前必须安装其原生扩展：

```python
# omni_flow/compute_flow/my_model.py
from omni_flow.deploy.launch import Role   # == RoleImpl

class MyModel(Role):
    def __init__(self, name, graph_path, config=None, **kwargs):
        # launch.py 通过 **kwargs 注入跨进程基础设施参数：
        #   global_config / resource_config / redis_host / redis_port /
        #   redis_db / redis_password，以及 worker.py 动态注入的分布式节点参数
        #   master_addr / master_port / node_rank / node_world_size /
        #   node_num_accelerators。
        # 透传给基类即可，无需逐一列出。
        super().__init__(name, graph_path, config, **kwargs)
```

> 构造函数除 `name`/`graph_path`/`config` 三个位置参数外，其余基础设施参数均为 keyword-only。自定义子类只要 `**kwargs` 透传给 `super().__init__()` 即可，框架保证注入参数与基类签名对齐。
>
> `ray_actor_options.inherit_driver_env=true` 会复制 driver 环境，但会过滤名称中包含 `PASSWORD`、`TOKEN`、`SECRET`、`CREDENTIAL`、`API_KEY`、`PRIVATE_KEY`、`ACCESS_KEY`、`AUTH`、`BEARER`、`COOKIE` 等标记的变量及已知云凭证/launch 参数文件变量。过滤是纵深防御，不是凭证传递接口；业务变量应通过 `env_vars` 显式声明。框架始终单独合并 driver 的 `PYTHONPATH`，无需为此开启全环境继承。

```yaml
roles:
  - name: my_model
    role_class: omni_flow.compute_flow.my_model.MyModel
    resource:
      replicas: 2
      accelerator: 4
    ray_actor_options:
      inherit_driver_env: true     # 继承 driver 环境，但过滤凭证类变量
      env_vars:
        MY_CUSTOM_VAR: "hello"     # 显式 env_vars 在继承值之后覆盖
```

---

## 八、注入到 Role Actor 进程的环境变量

框架在启动每个 Role Actor 时，通过 Ray `runtime_env.env_vars` 向进程注入以下环境变量。
角色实现中直接通过 `os.environ` 读取即可。

### 分布式通信参数

| 环境变量 | 示例值 | 说明 |
|---|---|---|
| `OMNI_FLOW_MASTER_ADDR` | `"10.0.1.1"` | `OMNI_FLOW_NODE_RANK=0` 节点的真实 IP 地址，在该节点上动态探测获取。所有节点共享同一值，用于初始化分布式通信（如 `torch.distributed`、sglang TP 初始化等） |
| `OMNI_FLOW_MASTER_PORT` | `"23456"` | `OMNI_FLOW_NODE_RANK=0` 节点动态绑定的空闲端口。与 `OMNI_FLOW_MASTER_ADDR` 共同确定 rendezvous 地址 |
| `OMNI_FLOW_NODE_RANK` | `"0"` / `"1"` / ... | 当前节点在本 replica 内的序号，**0-based**。`OMNI_FLOW_NODE_RANK=0` 的节点作为 master 节点；每个 Actor 收到的值不同，由该 replica 占用的 PG bundle 顺序决定（`_bundle_slices` 中靠前的 bundle 序号较小） |
| `OMNI_FLOW_NODE_WORLD_SIZE` | `"2"` | 本 replica 参与分布式的**总节点数**（即跨机 Actor 数量）。单机部署时值为 `"1"` |
| `OMNI_FLOW_NODE_NUM_ACCELERATORS` | `"8"` | 当前节点分配的加速卡数量，即 `CUDA_VISIBLE_DEVICES` 中的卡数。CPU-only 角色时值为 `"0"` |

### 加速卡可见性（由 Ray 管理，框架阻止覆盖）

| 环境变量 | 示例值 | 说明 |
|---|---|---|
| `CUDA_VISIBLE_DEVICES` | `"0,1,2,3"` | **GPU** 场景下当前节点对 CUDA 可见的**本地** GPU ID 列表。多机场景下每个节点的值均为本节点局部 ID（如节点 0 和节点 1 均可能是 `"0,1,...,7"`） |
| `ASCEND_RT_VISIBLE_DEVICES` | `"0,1"` | **NPU** 场景下的主可见性变量，与 Ray NPU accelerator manager 的键名一致（Ray 据此做卡分配） |
| `ASCEND_VISIBLE_DEVICES` | `"0,1"` | **NPU** 兼容键，与 `ASCEND_RT_VISIBLE_DEVICES` 同值。部分 `torch_npu` 版本读的是这个名字，框架两者都设以防不一致 |
| `TPU_VISIBLE_CHIPS` | `"0,1"` | **TPU** 场景下同等含义的变量 |
| `RAY_EXPERIMENTAL_NOSET_*_VISIBLE_DEVICES` | `"1"` | 阻止 Ray 根据 `num_gpus` 自动覆盖对应的可见性变量，确保框架设置的值生效（`*` 按加速卡类型对应 `CUDA` / `ASCEND_RT` / `ASCEND` / `TPU_VISIBLE_CHIPS`）。框架对所有 Role/MM actor 一律 `num_gpus=0`，可见性完全由注入的 `*_VISIBLE_DEVICES` 控制 |
| `OMNI_FLOW_NODE_OWNED_DEVICE_KEYS` | `"device:0,device:1"` | 本 Actor 在 MM 视角下持有的 device key 列表（逗号分隔）。共卡部署时，MM 进程看到的是本物理节点全部 bundle 物理卡的并集（排序去重），其内部 ordinal 0..N-1 对应该列表索引；本 Actor 据此从共享 buffer pool 中只取自己那几张卡的 KV cache buffer，使不同 bundle 的 worker 各自落在不同加速卡上 |

> 上述可见性变量（主键 + NOSET + NPU 兼容键）由 `worker.build_accelerator_visibility_env(kind, devices)` **统一生成**，worker（Role actor）与 launch（MM 子进程）两处复用同一张映射表，避免 GPU/NPU 键名在不同代码路径里各自硬编码导致漂移。

### Actor 标识

| 环境变量 | 示例值 | 说明 |
|---|---|---|
| `OMNI_FLOW_ACTOR_NAME` | `"group_llm_group_grp_replica_0_role_llm_ip_10.0.1.1_port_23456_replica_0_node_0"` | 当前 Actor 在 Ray GCS 中注册的 Named Actor 名称，可通过 `ray.get_actor(name)` 获取自身 handle |

### 日志

| 环境变量 | 示例值 | 说明 |
|---|---|---|
| `OMNI_FLOW_LOG_FILE` | `"/tmp/omni-flow/user-1000/roles/llm_replica0_rank0.log"` | 当前 Actor 独立的日志文件路径。`omni_flow.utils.logging` 在检测到此变量时会自动附加 FileHandler，每个 Actor 日志互不干扰 |

### MM 发现（有 Memory Manager 时注入）

| 环境变量 | 说明 |
|---|---|
| `__OMNI_FLOW_MM_NAME__` | MM 实例的注册名 |
| `__OMNI_FLOW_MM_ACTOR_NAME__` | Ray Named Actor 名称，用于 ping 健康检查 |
| `__OMNI_FLOW_MM_PORT__` | MM 实例端口 |
| `__OMNI_FLOW_MM_IPC_PATH__` | MM 实例 IPC 地址 |

> **使用示例**：在自定义 Role 中读取分布式参数
>
> ```python
> import os
>
> rank        = int(os.environ.get("OMNI_FLOW_NODE_RANK", "0"))
> world_size  = int(os.environ.get("OMNI_FLOW_NODE_WORLD_SIZE", "1"))
> master_addr = os.environ.get("OMNI_FLOW_MASTER_ADDR", "127.0.0.1")
> master_port = os.environ.get("OMNI_FLOW_MASTER_PORT", "29500")
> ```

---

## 九、MM（Memory Manager）联动机制

每个资源组可以配置一个 `memory_manager`。启动时**按物理节点（ray `node_id`）各起一个** `MemoryManagerActor`（不是按 PG bundle）：

1. 对该组 PG 的 bundle 按物理 `node_id` 去重，每个物理节点选一个代表 bundle，以 **Ray Named Actor** 形式启动 `MemoryManagerActor`。
   - PACK 单机多 bundle 场景（如 PD 分离 llm/llm_prefill 各占一卡落同节点）只起一个 MM，同节点所有 bundle 共用——这是 KV-sync 计数能在同一 MM 收齐的前提。
   - 多机 STRICT_SPREAD 场景每 bundle 独占一个物理节点，行为与单 bundle 一致。
2. MM Actor 在内部拉起 `omni_flow.data_flow.memory_manager` subprocess（动态端口 + IPC）。MM 子进程的可见设备变量（GPU 为 `CUDA_VISIBLE_DEVICES`、NPU 为 `ASCEND_RT_VISIBLE_DEVICES` + `ASCEND_VISIBLE_DEVICES`）被设为本物理节点上 PG 所有 bundle 物理卡的并集，使其能在每张卡上各建一个 HBM pool。`accelerator_kind` 也随 config 传给 MM，决定其 torch device 前缀（`cuda:` / `npu:` / `tpu:`）。内部只使用统一的 `accelerator_visible_devices` 字段，不保留 CUDA 专用旧字段。
3. Redis 密码不会进入 `--config-json` 或进程命令行；MM Actor 仅通过子进程环境变量 `OMNI_FLOW_MM_REDIS_PASSWORD` 传入，MM 入口读取后立即从环境删除，再写入构造参数。
4. MM 完成启动后将 `(port, ipc_path)` 原子写入临时 info_file；MM Actor 轮询该文件取回端点信息（**不依赖 Redis**），再用 TCP 连接测试确认端口就绪。等待超时由 `resources.ray.mm_actor_start_timeout_seconds` / `mm_info_timeout_seconds` 控制。MM 启动途中任一节点失败时，已启动的 MM 会被立即关闭并 kill。
5. 各角色 Actor 按其落点 bundle 注入对应**本节点 MM** 的发现环境变量（详见第八章“MM 发现”小节），保证 node-N 的 Role 连 node-N 的 MM（IPC 同机通道）。

后台 `GroupRestartMonitor` 使用 `resources.ray` 的通用故障观察配置：
`health_check_interval_seconds`（默认 10）、`health_probe_timeout_seconds`（默认 5）、
`health_failure_threshold`（默认 2）、`health_failure_window_seconds`（默认 10）。
同一成员连续失败次数和首次失败后的观察窗口必须同时达到门限，成功观察会清除累计。
业务请求失败不参与判活。普通计算 Actor 优先使用 GCS 状态，避免探测排在长请求后面；
脚本 Actor 还需检查它托管的子进程，不能以 Actor 本身在线代替子进程存活。

- **MM 故障**：向整组所有 Role 和 MM 提交终止，确认每个 Actor 为 DEAD，且全部节点
  本轮所有权 token 下的进程已退出，再重建全部 MM 和 Role。
- **Role 故障**：终止该资源组全部 Role，经过相同的退出屏障后统一重建，保留存活 MM。
  每轮生成新的整组 ready 声明与 barrier epoch。MM 仍在故障观察窗口时暂停角色单独重建。

`restart_termination_timeout_seconds`（默认 60）是全节点退出屏障的总预算。
节点不可达、进程权限不足或退出未确认时禁止启动下一轮。失败启动途中创建的 Actor
保留在 inventory，下次启动前也必须排空。Monitor 支持显式 `stop()`，退出期间禁止新建。
启动顺序只观察低顺序角色本身的 ready；LoadBalance 在实际分派前检查完整固定成员，
因此低顺序角色无需等待尚未启动的高顺序角色。短暂注册失联恢复后允许再次派发。

---

### 通用后台容量水位（watermark）

所有使用共享 MemoryManager 的 example 都可在 `memory_manager` 中配置：

```yaml
watermark_offload_enabled: null
watermark_trigger_free_ratio: 0.10
watermark_target_free_ratio: 0.20
watermark_interval_s: 0.10
watermark_max_slots_per_task: 32
```

省略开关或设为 `null` 时，默认在具备严格元数据确认及完整 provider
withdraw/republish 回调的运行时开启；缺少这些能力则关闭，不依据模型或角色名称判断。
显式 `false` 禁用，显式 `true` 缺少安全条件则报错。未显式指定时，运行时环境变量
`OMNI_FLOW_WATERMARK_OFFLOAD_ENABLED` 可覆盖自动策略；资源配置中的布尔值优先。

空闲容量达到或低于 10% 时开始后台维护，恢复到 20% 时停止。批量上限 32
表示每个任务的 slot 数，不是水位百分比。只有存在下一存储层的 tier 才参与维护；
正在使用的页和最后副本保护规则保持不变。example 可覆盖策略，但不应复制维护实现。
默认开启是容量管理策略，不代表已经证明所有负载的推理性能提升。

批量 COW 默认开启：同一次页复制的拷贝操作批量提交，等待完成后才发布目标页有效位置。
使用 `OMNI_FLOW_COW_BATCHED_COPY=0` 回退到原复制路径；`1` 显式开启。
`OMNI_FLOW_KV_COPY_BATCH_SIZE` 控制拷贝批量大小，默认 32。以上 COW 环境变量
由通用启动器透传给 MM，不需要 example 特化。已验证局部复制收益；端到端长尾仍有
波动，不保证所有负载加速。

## 十、KV-pool 同步屏障（共卡部署）

多个 role 通过 `layer` 共享同一张物理 GPU 时，各 role 加载权重速率不同：先调 `mem_get_info()` 的 role 看到的空闲 HBM 偏大，会超分配 KV pool。

`launch()` 启动时扫描 graph 中标记 `needs_kv_pool_barrier=True` 的 role，结合 layout 找出“同 `(group, bundle, device)` 上有 ≥2 个标记成员”的同步组，为每组生成一条 barrier（名字含 epoch + `expected` 计数），通过环境变量 `OMNI_FLOW_KV_BARRIERS` 注入对应 Actor。Actor 在评估剩余显存前先对齐到所有成员都已加载完权重。

初次启动的 epoch 包含启动时间、driver PID 和 group 实例序号；整组重启会生成新的 restart epoch。因此同一 group 的多个 `min_group_count` 实例、重启前后两代 Actor 都不会共享 Redis key。`expected` 按成员在该 device 上实际启动的 TP rank 数求和。

此机制为**优化项**：graph 加载失败或无共卡成员时只 warn、不阻塞启动，回退到“先到先评估”的行为。

## Shared Redis deployment

Redis access and lifecycle are centralized in [redis_management](../../utils/redis_management/README.md).
Use `--redis-mode remote|resource|local`. Resource mode uses an application-wide
`--redis-service`, an initial `--redis-master-ip`, and repeatable `--redis-sentinel`
seeds; independently launched resource groups can join the same topology.
Use `--redis-bootstrap` only for first creation. Explicit mode overrides loopback
inference. Rebuild the Control Flow native extension and Data Flow daemon after
updating the shared Rust connector.

## 十一、Ray-free 节点代理、健康监护与动态角色转换

- **Ray-free `NodeAgent` + `ClusterScheduler`**：`node_agent.py` 取代单点 Ray Head，在每个宿主机上以本地进程组 + `NativeProcessFence` 托管 Role 与 Memory Manager 子进程；通过 Rust `ClusterScheduler` 在 Redis 内完成节点发现、单调 epoch Leader 选举、多节点 Gang（如 EP16/EP32）原子分配与层叠共卡。
- **统一加速卡可见性与无卡隔离**：`worker.py` 的 `build_accelerator_visibility_env`、`detect_visible_accelerator_env`、`clear_accelerator_visibility_env` 为 GPU（`CUDA_VISIBLE_DEVICES`）、NPU（`ASCEND_RT_VISIBLE_DEVICES` / `ASCEND_VISIBLE_DEVICES`）和 TPU（`TPU_VISIBLE_CHIPS`）提供单一事实源；无卡角色（`accelerator_ids=[]`）自动清理并屏蔽继承的加速卡可见性变量，避免泄漏宿主机卡。
- **健康探针与 `/drain` 保护**：角色层统一通过 `omni_flow/control_flow/sdk/health.py` 的 `ComputeHealthTracker`（区分 `idle` / `busy` / `stalled` / `fatal`）和 `/_role_status_` 上报真实计算进度；`NodeAgent` 暴露 `GET /health`、`GET /ready` 与 `POST /drain`。`/drain` 默认仅允许回环访问，远程调用需提供 `OMNI_FLOW_NODE_DRAIN_TOKEN`（`X-Omni-Drain-Token` 或 `Authorization: Bearer`），且 `timeout` 限制在 `[1, 300]` 秒。
- **动态角色转换与集群自动配比**：`resource_conversion.py` 按 `draining_wait → tearing_down → launching → committing` 执行多实例并行排空与原子替换；`cluster_reconciler.py` 支持 `manual` 与 `ratio_auto` 模式自动维护多组配比与节点删除代价。Kubernetes 集成见 [`../k8s/README.md`](../k8s/README.md)。
