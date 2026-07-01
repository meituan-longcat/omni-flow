# Omni-flow `launch` 使用文档

## 一、模块文件结构

```
launch/
├── __init__.py            # 公共 API 导出（launch / ResourceConfig / Role）
├── config.py              # 配置模型、YAML 解析（v2 schema）、PG 形状与卡切片推算
├── worker.py              # Ray Worker 管理（ClassWithInitArgs、RayWorkerGroup 等）
├── launch.py              # 核心启动逻辑（PG 创建、MM Actor、角色启动、监控）
├── kv_barrier_planner.py  # 共卡部署下的 KV-pool 显存评估同步屏障规划
├── ray_env_guard.py       # ray.init() 期间临时剔除 LD_PRELOAD/PYTHONPATH 阻塞项
├── daemon.py              # 后台守护进程管理
├── cli.py                 # Click 命令行接口
└── start.sh               # 一键脚本（起 Redis、清旧进程、调 serve）
```

> 资源配置 schema 的完整字段定义、推导规则与 v1→v2 迁移说明见同目录 [`SCHEMA_V2.md`](./SCHEMA_V2.md)。

---

## 二、核心设计

理解以下三点，能快速看懂整个模块"为什么这么设计"。

### 2.1 以单副本为资源单元 → resource group 是弹性管理边界

资源声明的最小单元是**单个副本**：`role.resource` 只描述一个副本的形状（几卡 `accelerator`、跨几机 `nodes`），副本之间同构。集群整体形状（PG 几个 bundle、每 bundle 几卡）和���理卡号都由框架从这些副本声明**反推**出来（`config._compute_group_layout`），不需要用户手写。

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

> 出现任何 v1 字段（`num_nodes`、`accelerators_per_node`、`cpus_per_node`、`group_replicas`、`roles[].replicas`、`roles[].resources`(复数)、`roles[].placement`）会在解析时**直接报错并给出迁移提示**，不做静默兼容。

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
          role_class: omni_flow.compute_flow.TextEncoderBackend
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
      accelerator_kind: GPU          # GPU / NPU / TPU
      accelerator_type: A100         # 可选，Ray 节点 ray.io/accelerator-type 标签过滤
      placement_strategy: STRICT_SPREAD  # 可选，覆盖默认策略；硬保证每 bundle 落独立物理节点
      label_selector:                # 可选，bundle 节点标签选择器（更细粒度优先调度）
        region: sh
        driver: "575"
      memory_manager:
        hbm_capacity_gb: [40, 40, 40, 40, 40, 40, 40, 40]
        cpu_capacity_gb: 32
        disaggregation_ib_device: "mlx5_0"   # InfiniBand 设备（PD 分离 KV 传输）
      roles:
        - name: llm
          role_class: omni_flow.compute_flow.llm.SglangBackend
          resource:
            replicas: 2
            accelerator: 16
            nodes: 2
```

### 调度策略 `placement_strategy`

group 级可选字段，取值 ∈ `{PACK, SPREAD, STRICT_PACK, STRICT_SPREAD}`（大小写不敏感）。不填时按 layout 自动推断：

| 场景 | 默认策略 | 含义 |
|---|---|---|
| 纯 CPU（`acc_per_node == 0`） | `SPREAD` | 提高容错 |
| GPU 单 bundle（`num_nodes == 1`） | `PACK` | 单机，无需分散 |
| GPU 多 bundle（`num_nodes > 1`） | `SPREAD`（软） | 能跨机就跨机；机器不足回退同机**不报错** |

> 生产跨机要硬保证"每 bundle 一台独立机"，显式写 `placement_strategy: STRICT_SPREAD`（机器不足则调度失败而非回退同机）。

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
#   'monitors': [GroupRestartMonitor, ...]
# }
```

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

向 daemon 发送 SIGTERM，等待优雅退出（超时后 SIGKILL）。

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

角色类继承自 `Role`（实际为 `omni_flow.control_flow.roles.role.RoleImpl`，由本模块 `__init__.py` 导出为 `Role`），通过 `role_class` 字段指定全路径。不指定 `role_class` 时默认使用基类 `Role`：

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

```yaml
roles:
  - name: my_model
    role_class: omni_flow.compute_flow.my_model.MyModel
    resource:
      replicas: 2
      accelerator: 4
    ray_actor_options:
      inherit_driver_env: true     # 继承 driver 进程环境变量
      env_vars:
        MY_CUSTOM_VAR: "hello"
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
| `CUDA_VISIBLE_DEVICES` | `"0,1,2,3"` | 当前节点上对 CUDA 可见的**本地** GPU ID 列表。多机场景下每个节点的值均为本节点局部 ID（如节点 0 和节点 1 均可能是 `"0,1,...,7"`） |
| `ASCEND_VISIBLE_DEVICES` | `"0,1"` | NPU 场景下同等含义的变量 |
| `RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES` | `"1"` | 阻止 Ray 根据 `num_gpus` 自动覆盖 `CUDA_VISIBLE_DEVICES`，确保框架设置的值生效。框架对所有 Role/MM actor 一律 `num_gpus=0`，GPU 可见性完全由注入的 `CUDA_VISIBLE_DEVICES` 控制 |
| `OMNI_FLOW_NODE_OWNED_DEVICE_KEYS` | `"device:0,device:1"` | 本 Actor 在 MM 视角下持有的 device key 列表（逗号分隔）。共卡部署时，MM 进程看到的是本物理节点全部 bundle 物理卡的并集（排序去重），其内部 ordinal 0..N-1 对应该列表索引；本 Actor 据此从共享 buffer pool 中只取自己那几张卡的 KV cache buffer，使不同 bundle 的 worker 各自落在不同 GPU 上 |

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
2. MM Actor 在内部拉起 `omni_flow.data_flow.memory_manager` subprocess（动态端口 + IPC）。MM 子进程的 `CUDA_VISIBLE_DEVICES` 被设为本物理节点上 PG 所有 bundle 物理卡的并集，使其能在每张卡上各建一个 HBM pool。
3. MM 完成启动后将 `(port, ipc_path)` 原子写入临时 info_file；MM Actor 轮询该文件取回端点信息（**不依赖 Redis**），再用 TCP 连接测试确认端口就绪。
4. 各角色 Actor 按其落点 bundle 注入对应**本节点 MM** 的发现环境变量（详见第七章"MM 发现"小节），保证 node-N 的 Role 连 node-N 的 MM（IPC 同机通道）。

后台 `GroupRestartMonitor` 每 10 秒巡检一次，按故障类型**差异化重启**：

- **MM 故障**（MM 持有整组共享内存，挂掉则组内所有 Role 状态不可恢复）→ **整组重启**：先 kill 该组所有 Role Actor，再杀残留 MM，最后重建所有节点 MM + 所有 Role。
- **单 Role 故障**（MM 正常）→ **仅重启该角色**：kill 该 Role 的全部副本 Actor 并重新拉起，不影响 MM 和其他 Role。

> 重启时会用新的 `epoch` 重新规划 KV-pool barrier（见 `kv_barrier_planner.py`），避免旧的 Redis 计数干扰新一轮同步。

---

## 十、KV-pool 同步屏障（共卡部署）

多个 role 通过 `layer` 共享同一张物理 GPU 时，各 role 加载权重速率不同：先调 `mem_get_info()` 的 role 看到的空闲 HBM 偏大，会超分配 KV pool。

`launch()` 启动时扫描 graph 中标记 `needs_kv_pool_barrier=True` 的 role，结合 layout 找出"同 (group, bundle, device) 上有 ≥2 个标记成员"的同步组，为每组生成一条 barrier（名字含 epoch + `expected` 计数），通过环境变量 `OMNI_FLOW_KV_BARRIERS` 注入对应 Actor。Actor 在评估剩余显存前先对齐到所有成员都已加载完权重。

此机制为**优化项**：graph 加载失败或无共卡成员时只 warn、不阻塞启动，回退到原先"先到先评估"的行为。
