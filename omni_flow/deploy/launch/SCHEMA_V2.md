# Resource YAML Schema v2 设计与迁移文档

本文档定义 omni-flow `resource.yaml` 的新版 schema（v2），并给出与现有 v1 的字段对照、迁移示例、内部推导规则、错误处理、风险与对策。代码改造依据本文档进行。

---

## 一、设计目标

1. **隐藏物理卡号**：用户不再手写 `accelerator_cards`，物理卡分配由 launch 层从 PG bundle 顺序自动切片
2. **资源声明聚合**：role 的 `replicas` / `accelerator` / `cpu` / `nodes` / `layer` 收到 `resource` 一个字段里
3. **删除推算冗余**：group 级 `num_nodes` / `accelerators_per_node` / `cpus_per_node` / `group_replicas` 全部从 yaml 删除，由 role 的 `resource` 反推
4. **显式 co-locate**：通过 role 级 `layer` 字段表达多 role 共享同一组物理卡的语义
5. **小数 accelerator**：layer ≥ 1 的 role 允许 `accelerator < 1`，表示从已有的物理卡上"再叠一层"轻量进程，不向 PG 申请额外配额

---

## 二、v2 完整 schema

```yaml
resources:
  resource_groups:
    - name: <str, required>
      min_group_count: <int ≥ 0, default 1>
      accelerator_kind: <GPU | NPU | TPU, default GPU>
      accelerator_type: <str, optional>           # Ray 节点标签过滤
      label_selector: <map<str,str>, optional>    # bundle_label_selector
      placement_strategy: <PACK|SPREAD|STRICT_PACK|STRICT_SPREAD, optional>  # 见 §4.6
      memory_manager:                             # 整体保留 v1 结构
        cpu_capacity_gb: <float>
        global_params_cpu_ratio: <float>            # 规范键；向后兼容别名 global_params_cpu_radio
        global_params_ssd_ratio: <float>            # 规范键；向后兼容别名 global_params_ssd_radio
        global_params_cpu_capacity_gb: <float>      # 与 global_params_cpu_ratio/radio 互斥
        global_params_ssd_capacity_gb: <float>      # 与 global_params_ssd_ratio/radio 互斥
      roles:
        - name: <str, required>
          role_class: <python.dotted.path 或 脚本路径(.sh/.py), optional>
          resource:
            replicas: <int ≥ 1, default 1>
            accelerator: <number ≥ 0, default 0>  # layer 0 必须整数；layer ≥ 1 可小数
            nodes: <int ≥ 1, default 1>           # 该 role 单副本跨多少个节点
            cpu: <number ≥ 0, default 0>
            layer: <int ≥ 0, default 0>           # co-locate 分组
          ray_actor_options:                      # 整体保留 v1 结构
            inherit_driver_env: <bool>
            env_vars: <map<str,str>>
```

### 字段必选性

| 字段                             | 必选 | 默认  | 说明                                   |
|----------------------------------|------|-------|----------------------------------------|
| `resource_groups[].name`         | ✓    | —     |                                        |
| `resource_groups[].roles[].name` | ✓    | —     |                                        |
| `roles[].resource`               | ✓    | —     | 至少声明 `cpu` 或 `accelerator` 之一 > 0 |
| `roles[].resource.replicas`      | —    | 1     |                                        |
| `roles[].resource.accelerator`   | —    | 0     |                                        |
| `roles[].resource.nodes`         | —    | 1     |                                        |
| `roles[].resource.cpu`           | —    | 0     |                                        |
| `roles[].resource.layer`         | —    | 0     |                                        |

---

## 三、v1 vs v2 字段对照

### 删除字段

| v1                                               | 处理     | 替代                                               |
|--------------------------------------------------|----------|----------------------------------------------------|
| `resource_groups[].num_nodes`                    | 删       | 由 roles 反推                                      |
| `resource_groups[].accelerators_per_node`        | 删       | 由 `role.resource.accelerator // role.resource.nodes` 反推 |
| `resource_groups[].cpus_per_node`                | 删       | bundle CPU 自动按 role.resource.cpu 累加           |
| `resource_groups[].group_replicas`               | 删       | 直接用 `role.resource.replicas`                    |
| `roles[].replicas`                               | 移位     | → `roles[].resource.replicas`                      |
| `roles[].resources` (注意复数)                   | 改名     | → `roles[].resource` (单数)                        |
| `roles[].placement`                              | 删       | layer + 自动切片                                   |
| `roles[].placement.accelerator_cards`            | 删       | 自动切片                                           |
| `roles[].placement.nodes`                        | 删       | CPU-only role 默认落 bundle-0；其他场景由 layer 决定 |

### 保留字段

`name` / `min_group_count` / `accelerator_kind` / `accelerator_type` / `label_selector` / `memory_manager` / `roles[].name` / `roles[].role_class` / `roles[].ray_actor_options`。

---

## 四、内部推导规则

### 4.1 单 role 形状

```
role.replicas       条副本
role.accelerator    每副本总卡数 (跨节点合计)
role.nodes          每副本跨节点数
→ 每副本每节点卡数 = role.accelerator / role.nodes  (必须整除)
→ 每副本节点列表   = [bundle_i, bundle_{i+1}, ..., bundle_{i+role.nodes-1}]
```

### 4.2 同 layer 内部切片顺序

**layer 0（整 bundle 模式）**：按 yaml 中 role 出现顺序、replica_idx 递增顺序，从 PG bundle 中顺次切片。

```
cursor = 0
for role in roles_in_layer (按 yaml 顺序):
    for replica_idx in 0..role.replicas-1:
        assign bundles[cursor : cursor + role.nodes]
        cursor += role.nodes
```

> **重要**：cursor 推进的是"节点（bundle）数"，不是卡数。每个 bundle 已经按 `acc_per_node` 整体分配。

**叠加 layer**：分两种模式落点，同一 layer 按物理卡累计配额，不同 layer 独立计算：

- **整 bundle 模式**（`accelerator >= acc_per_node`，如 TP 跨卡）：仍要求连续 `nodes` 个整节点空闲（`used[b]==0`），按 bundle 对齐分配。
- **子集模式**（`accelerator < acc_per_node` 或小数）：多个 replica 采用**跨 bundle 轮询（round-robin）**——从轮询指针 `rr` 起找下一个仍有空位的 bundle，分到后 `rr` 推进到下一个节点。`rr` 在同一 layer 内**跨 role 持续推进**（不在每个 role 重置），使同一 role 的多副本、以及同 layer 多个子集 role 的副本尽量**均匀摊到不同节点**。

  例：2 节点 × 2 卡，`vision`/`decoder` 各 `replicas: 2`、`accelerator: 1` → `vision` 落 node0:cuda0 / node1:cuda0，`decoder` 落 node0:cuda1 / node1:cuda1（均匀跨机，无卡冲突）。

  `0 < accelerator < 1` 按小数配额共享同一张卡。例如单卡上
  `replicas: 4, accelerator: 0.25` 的四个副本均看到该卡；第五个副本会超额报错。
  整卡副本不能使用同一 layer 已被小数副本部分占用的卡。小数配额是部署容量声明，
  不提供显存或 GPU 执行时间的硬隔离；跨 layer 共置也需要用户预算实际显存。

  > 单节点场景（`num_nodes == 1`）退化为「同一 bundle 内顺次切 local id」，与改动前一致（如 hunyuan e2e：vision=cuda0、decoder=cuda1）。

### 4.3 跨 layer 推算 PG 形状

显式 layer 0 仍提供物理容量。若编号从非零开始，选择第一个全部使用整卡的 layer
作为容量层，再将其余 layer 作为叠加层。例如 encoder 位于 layer 1、每副本 0.25 卡，
LLM 位于 layer 2、每副本 1 卡时，由 LLM 层提供 PG 容量。仅有小数层时拒绝启动。

```python
# 每 layer 总卡数（小数允许，layer ≥ 1）
layer_acc_total[L] = sum(role.replicas * role.accelerator for role in layer L)

# PG 整体形状：由 layer 0 决定（layer ≥ 1 为 co-locate，不增加物理卡需求）
PG.acc_per_node = layer0.accelerator // layer0.nodes   # layer 0 内所有 role 须一致
PG.num_nodes    = sum(role.replicas * (role.accelerator // PG.acc_per_node) for role in layer 0)
PG.acc_total    = PG.acc_per_node * PG.num_nodes
```

> **PG 形状只看 layer 0**：layer ≥ 1 的 role 必须能放进 layer 0 已申请的 bundle 里，放不下会报「超出 PG 容量」错误。若希望某条链路独占一个节点（如 node0=llm、node1=diffusion），把它也声明为 `layer: 0`，使其各自贡献一个 bundle。

> **`num_nodes` = bundle 数，不一定 = 物理节点数**：`PG.num_nodes` 是 PG 的 bundle 个数。一个 bundle 是否落到独立物理机，取决于调度策略（§4.6）。默认软 `SPREAD` 尽量分散但不强制——同一台多卡机可能承载多个 bundle；要硬保证「每 bundle 一台独立机」，用 `placement_strategy: STRICT_SPREAD`。

> **layer ≥ 1 的 `nodes` 字段**：仅在「整 bundle 模式」（`accelerator >= acc_per_node`）有效，且必须满足 `accelerator / nodes == acc_per_node`（即 `bundles_needed == nodes`），否则报错（不再静默忽略）。「子集模式」（`accelerator < acc_per_node`）占不满 1 个 bundle，天然无法跨节点，`nodes > 1` 直接报错。

> **co-locate 语义**：layer ≥ 1 的 role 不增加 PG 物理卡需求，它们的 actor 落到 §4.2 推算出的 bundle 上（整 bundle 模式与同 replica_idx 的 layer-0 对齐；子集模式按 round-robin 分布），Ray 配额按 0 申请。

### 4.4 layer 编号归一化

yaml 里 `layer` 可以写任意非负整数。framework 内部将 layer 集合按值排序，重映射为 0..K-1。即 `layer: 0/3/7` 等价 `0/1/2`。`layer: 0` 始终是基础层（决定 PG 形状）。

### 4.5 CPU-only role

`accelerator == 0` 的 role 不参与 layer / PG GPU 配额计算。actor 落到 bundle-0（与 v1 行为一致）。`layer` 字段对它无效（写了也忽略，并产生 warning）。

### 4.6 调度策略与容量预检

**`placement_strategy`（group 级，可选）**：覆盖 PG 的 Ray 调度策略，取值 ∈ `{PACK, SPREAD, STRICT_PACK, STRICT_SPREAD}`（大小写不敏感）。不填时按 layout 自动推断（`launch._ray_strategy`）：

| 场景 | 默认策略 | 含义 |
|------|----------|------|
| 纯 CPU（`acc_per_node == 0`） | `SPREAD` | 提高容错 |
| GPU 单 bundle（`num_nodes == 1`） | `PACK` | 单机，无需分散 |
| GPU 多 bundle（`num_nodes > 1`） | `SPREAD`（软） | 能跨机就跨机；机器不足回退同机**不报错**（保护单机多-bundle 开发） |

> 真要硬保证「每 bundle 落到不同物理节点」（生产跨机），显式写 `placement_strategy: STRICT_SPREAD`——此时机器不足会**调度失败**而非回退同机。

**启动前容量预检（`launch._precheck_cluster_capacity`）**：申请 PG 之前读 `ray.nodes()` 校验集群容量，不足直接抛 `RuntimeError`（秒级可定位，替代 `pg.ready()` 干等 300s 才超时）。校验项：

- 集群可见加速卡总数 ≥ 需求总数（`num_nodes × acc_per_node`）；
- 「单节点 ≥ acc_per_node」的合格节点数 ≥ `num_nodes`（保证按 bundle 粒度放得下）；
- `STRICT_SPREAD` 额外要求 alive 节点数 ≥ `num_nodes`（每 bundle 必须独立节点）。

纯 CPU group 跳过加速卡校验。

---

## 四点五、`role_class` 的两种启动方式（Python 类 / 脚本）

`role_class` 按后缀分流为两条启动路径，YAML 写法完全一致，框架在 `_launch_one_role`
里自动判定：

| `role_class` 形态            | 判定             | 启动方式                                        | 典型场景                         |
|------------------------------|------------------|-------------------------------------------------|----------------------------------|
| `module.path.ClassName`      | 不以 `.sh/.py` 结尾 | Ray Actor 反射实例化（`RayWorkerGroup`）        | 常规 Python RoleImpl（默认）     |
| `xxx.sh`                     | 以 `.sh` 结尾    | `ShellRoleActor` → `subprocess.Popen(["bash", …])` | 起 tritonserver 等需脚本拉起的服务 |
| `xxx.py`                     | 以 `.py` 结尾    | `ShellRoleActor` → `subprocess.Popen([python, …])` | 独立 python 进程自管生命周期     |

两条路径**共用同一套分布式环境变量注入**（`worker.build_bundle_env`），保证
`master_addr/port`、`CUDA_VISIBLE_DEVICES`、MM 发现 env、KV barrier env 语义一致。

### 脚本型 role 的运行契约

`ShellRoleActor` 只是「进程保姆」：在目标 PG bundle 上 `Popen` 拉起脚本，把环境变量透传给子进程，
后台线程监控子进程存活。**真正的 RoleImpl 逻辑由脚本进程自行实现**——框架提供两个环境变量接入入口：

**入口一：`from_env()`——一次性构造并返回实例**（`__init__` 不需要在 `super().__init__` 之前用构造参数）：

```python
# 脚本内（xxx.py），或 tritonserver python backend 的 model.py initialize() 里：
from omni_flow.control_flow.roles.role import RoleImpl
role = RoleImpl.from_env()   # 从环境变量读全部参数并实例化
role.start()                 # 注册服务发现，之后即可 graph_call
# 派生类（其 __init__ 内已 self.start()）：Entry.from_env()
```

**入口二：`fill_from_env()`——补齐 None 参数后返回完整 dict**（派生类 `__init__` 在 `super().__init__`
**之前**就要用 config 等参数时用它，如 `SglangBackend` 一进来就读 `config["backend_params"]`）：

```python
class SglangBackend(RoleImpl):
    def __init__(self, name=None, graph_path=None, config=None, **kwargs):
        # 把收到的参数交给框架用环境变量补齐（为 None 的标准参数用 env 填充）
        filled = RoleImpl.fill_from_env(
            name=name, graph_path=graph_path, config=config, **kwargs,
        )
        config = filled["config"]           # 已从 OMNI_FLOW_CONFIG_PATH 补齐
        backend_params = config["backend_params"]
        ...                                  # 用 config 做业务初始化
        super().__init__(**filled)           # 完整参数一次性透传给基类
        self.start()

# 脚本侧：SglangBackend()（全走 env 补齐），或显式传参覆盖 env
```

> `fill_from_env` 合并规则：显式传入的**非 None** 值优先于 env（可覆盖）；传入 None 的标准参数用 env
> 补齐；env 里没有的业务自定义键原样保留（含 None）。`from_env` 等价于 `cls(**_env_kwargs())` 再叠加
> overrides。两者共用同一套环境变量解析（`RoleImpl._env_kwargs`），约定单点维护。

两个入口读取的环境变量（框架在 launch 时统一注入，业务无需手写解析）：

| 环境变量                     | 含义                                             |
|------------------------------|--------------------------------------------------|
| `OMNI_FLOW_ROLE`             | 角色名（必需）                                   |
| `OMNI_FLOW_GRAPH_PATH`       | 图路径；**多图用 `;` 分号拼接**，内部 split 还原成 list |
| `OMNI_FLOW_CONFIG_PATH`      | app `config.yaml` 路径（子进程重读解析，得到 config/global_config） |
| `OMNI_FLOW_RESOURCE_PATH`    | `resource.yaml` 路径（子进程 `parse_resource_config` 重读得到 resource_config） |
| `OMNI_FLOW_REDIS_HOST/PORT/DB` | Redis 连接参数                                   |
| `OMNI_FLOW_REDIS_PASSWORD`   | Redis 密码（仅在配置了密码时注入）               |
| `OMNI_FLOW_MASTER_ADDR/PORT` | 本 replica rank-0 节点 IP + 动态端口（分布式 master 通道） |
| `OMNI_FLOW_NODE_RANK/WORLD_SIZE/NUM_ACCELERATORS` | 本进程在 replica 内的 rank、跨节点总数、可见卡数 |
| `CUDA_VISIBLE_DEVICES`（或对应加速卡 env） | 本 role 实际可见的物理卡号            |
| `__OMNI_FLOW_MM_*__`         | 本节点 MemoryManager 的发现信息（IPC 同机通道）  |

> **config / resource 传文件路径重读**：不把已解析的大 dict 序列化进环境变量，而是注入文件路径，
> 子进程用与 Python actor 路径**完全相同**的解析函数（`replace_yaml_with_envs` +
> `_resolve_role_config_with_extends` + `parse_resource_config`）重读，保证两条路径语义一致。
>
> 注意：`ray_actor_options.env_vars` 里的业务自定义变量会**覆盖**框架注入的同名变量；
> driver 的 `PYTHONPATH` 会前置合并（`driver:existing`），保证子进程能 `import omni_flow`。

### RoleImpl 状态机与 `/status` ZMQ 路由

`RoleImpl` 维护一个生命周期状态字段 `_status`，并在 ZmqServer 上注册 `ROUTE_STATUS`
（`/_role_status_`）路由对外暴露：

| 状态           | 含义                                              |
|----------------|---------------------------------------------------|
| `initializing` | `__init__` 完成、`start()` 尚未跑完（图已解析，基础设施未就绪） |
| `ready`        | `start()` 成功：服务发现心跳已起、可对外 `graph_call`   |
| `failed`       | `start()` 抛异常（错误串存 `_start_error`）        |
| `stopping` / `stopped` | `stop()` 进行中 / 已完成                    |

`/status` 回包：`{role, status, ready, started, alive, instance_id, error, pid}`。

### 判活逻辑（ShellRoleActor.is_alive）

比裸进程存活更精确，分两段：

1. **进程死** → 直接 False（快路径，无网络开销），触发 `GroupRestartMonitor` 整组角色重启。
2. **进程活** → 经服务发现查到子进程 RoleImpl 的 `ip:port`，用裸 pyzmq DEALER 问 `/status`：
   - `ready==True` → alive（并缓存，之后只快判进程存活）；
   - 未 ready：**冷启动宽限期**内（默认 300s，`OMNI_FLOW_SHELL_READY_GRACE_SEC` 可调，
     匹配 tritonserver / 模型加载耗时）只要进程活就容忍返回 True；超过宽限期仍非 ready
     才判死。ZMQ / 服务发现查询任何异常都按「进程存活即容忍」降级，避免抖动误杀。

### 生命周期与资源回收

- 子进程通过 Linux `PR_SET_PDEATHSIG(SIGKILL)` 绑定到 `ShellRoleActor`：actor 崩溃 / 被
  `ray.kill` 时内核立即回收子进程，避免重启时**显存泄漏 / 端口占用**（非 Linux 平台静默跳过）。
- 优雅停止（`stop()`）走 `SIGTERM` → 10s 超时 `SIGKILL`；日志写到
  `/tmp/omni-flow/user-<uid>/roles/<role>_shell_<ts>.log`。

---

## 五、校验规则

启动时 `parse_resource_config` 进行的校验，按出现顺序：

1. **Pydantic 结构校验**：字段类型、范围（如 `replicas ≥ 1`、`nodes ≥ 1`）
2. **resource 至少声明一项**：`accelerator > 0` 或 `cpu > 0`，否则报错
3. **整除**：`role.accelerator % role.nodes == 0`（整数 accelerator）
4. **小数 accelerator 限制**：
   - 仅允许 `layer ≥ 1` 时使用
   - `nodes > 1` 时不允许小数（跨节点共享语义复杂，先禁掉）
5. **layer 0 至少有一个 GPU role**：否则不存在物理卡基础，报错并提示用户至少把一个 GPU role 设为 layer 0
6. **layer ≥ 1 的容量约束**：
   - `layer_acc_total[L] ≤ layer_acc_total[0]`：非 0 layer 不能要求比 layer 0 更多的卡
   - `layer_max_per_node[L] ≤ layer_max_per_node[0]`
7. **layer 内副本对齐**：layer ≥ 1 的 role 的 `replicas × nodes` 必须能整齐覆盖到 layer 0 的某段 bundle 上（如 layer 0 划分了 4 段每段 2 节点，layer 1 想 co-locate 必须也是 8 个节点的整块结构）

任一校验失败时给出**具体的 v1→v2 迁移提示**，例如：

```
[Config Error] resource_groups[0].roles[0]: 字段 `replicas` 已迁移到
`resource.replicas`。
旧: roles[0].replicas: 4
新: roles[0].resource.replicas: 4

详见 omni_flow/deploy/launch/SCHEMA_V2.md
```

旧字段不会"静默被忽略"——出现 `placement` / `accelerators_per_node` / `num_nodes` / `group_replicas` / 顶层 `replicas` / `resources`(复数) 等任何 v1 字段时直接报错。

---

## 六、迁移示例

### 6.1 hunyuan_image_3（单节点 TP=2）

**v1**：

```yaml
resources:
  resource_groups:
    - name: decode_group
      min_group_count: 1
      num_nodes: 1
      accelerators_per_node: 2
      accelerator_kind: GPU
      memory_manager: { hbm_capacity_gb: [0,0], cpu_capacity_gb: 8, ... }
      roles:
        - name: llm
          role_class: omni_flow.compute_flow.llm.llm_backend.SglangBackend
          replicas: 1
          resources:
            accelerator: 2
          placement:
            accelerator_cards: "0"      # ← bug: 只指定 1 张卡，但需要 2 张
        - name: entry
          role_class: omni_flow.examples.hunyuan_image3.entry.Entry
          replicas: 1
          resources:
            cpu: 2
          placement:
            nodes: 0
```

**v2**：

```yaml
resources:
  resource_groups:
    - name: decode_group
      min_group_count: 1
      memory_manager: { hbm_capacity_gb: [0,0], cpu_capacity_gb: 8, ... }
      roles:
        - name: llm
          role_class: omni_flow.compute_flow.llm.llm_backend.SglangBackend
          resource:
            replicas: 1
            accelerator: 2
        - name: entry
          role_class: omni_flow.examples.hunyuan_image3.entry.Entry
          resource:
            replicas: 1
            cpu: 2
```

**推导**：layer 0 → `acc_total=2, acc_per_node=2, num_nodes=1`。llm 拿 bundle-0 的 2 张卡，CUDA_VISIBLE_DEVICES=`0,1`。entry 落 bundle-0（CPU-only）。**v1 中的 bug 在 v2 自动消除**。

### 6.2 8 卡机 4 副本 TP=2

**v2**：

```yaml
roles:
  - name: llm
    role_class: ...SglangBackend
    resource:
      replicas: 4
      accelerator: 2
```

**推导**：layer 0 → `acc_total=8, acc_per_node=2, num_nodes=4`。4 个副本各拿一个 bundle×2 卡。

### 6.3 双节点 TP=16（单副本跨机）

**v2**：

```yaml
roles:
  - name: llm
    role_class: ...SglangBackend
    resource:
      replicas: 1
      accelerator: 16
      nodes: 2                # 单副本跨 2 节点
```

**推导**：`acc_total=16, acc_per_node=8, num_nodes=2`。该 replica 的两个 actor 分别落 bundle-0 / bundle-1，每个看到 8 张卡。`OMNI_FLOW_NODE_RANK=0/1`、`OMNI_FLOW_NODE_WORLD_SIZE=2`。

### 6.4 flux_diffusion_split（4 个 role co-locate 在同一张卡）

**v1**（3 个 GPU role 都写 `accelerator_cards: "0"`，是隐式 co-locate，框架并未真正校验）：

```yaml
roles:
  - name: text_encoder
    replicas: 1
    resources: { accelerator: 1 }
    placement: { accelerator_cards: "0" }
  - name: diffusion
    replicas: 1
    resources: { accelerator: 1 }
    placement: { accelerator_cards: "0" }
  - name: decoder
    replicas: 1
    resources: { accelerator: 1 }
    placement: { accelerator_cards: "0" }
  - name: entry
    replicas: 1
    resources: { cpu: 2 }
    placement: { nodes: 0 }
```

**v2**：

```yaml
roles:
  - name: text_encoder
    role_class: ...encoder.text_encoder.role.BatchedTextEncoderRole
    resource:
      replicas: 1
      accelerator: 1
      layer: 0                  # 占第 0 层，决定 PG 形状
  - name: diffusion
    role_class: ...DiffusionSglangBackend
    resource:
      replicas: 1
      accelerator: 1            # 整数：与 text_encoder 同卡，但作为独立进程占据 layer 1
      layer: 1
  - name: decoder
    role_class: ...DecoderBackend
    resource:
      replicas: 1
      accelerator: 1
      layer: 2
  - name: entry
    role_class: ...Entry
    resource:
      replicas: 1
      cpu: 2
```

**推导**：
- layer 0 → `acc_total=1`
- layer 1 → `acc_total=1`
- layer 2 → `acc_total=1`
- PG `acc_total = max = 1, num_nodes = 1`
- text_encoder 拿 bundle-0 1 卡，`num_gpus=1`
- diffusion / decoder 共用 bundle-0 同一张卡，`num_gpus=0`，`CUDA_VISIBLE_DEVICES=0`
- entry CPU-only 落 bundle-0

### 6.5 PD 分离（2 张卡，prefill + decode 各占独立卡，但 KV-offload 进程和它们共卡）

```yaml
roles:
  - name: prefill
    role_class: ...PrefillBackend
    resource:
      replicas: 1
      accelerator: 1
      layer: 0
  - name: decode
    role_class: ...DecodeBackend
    resource:
      replicas: 1
      accelerator: 1
      layer: 0                  # 同 layer 0，与 prefill 各占 1 卡（横向铺开）
  - name: kv_offload
    role_class: ...KvOffload
    resource:
      replicas: 2
      accelerator: 0.5
      layer: 1                  # 与 layer 0 的 prefill+decode 共卡
```

**推导**：
- layer 0 → `acc_total = 1+1 = 2`，prefill 拿 bundle-0、decode 拿 bundle-1
- layer 1 → `acc_total = 2 × 0.5 = 1.0`（小数允许）；2 个副本分别和 prefill、decode 共卡
- PG `acc_total = 2, num_nodes = 2 (per_node=1)` 或 `1 (per_node=2)`，由集群拓扑决定

---

## 七、PG 切片到节点的策略

`PG.acc_total` 和 `PG.acc_per_node` 决定 bundle 形状后，节点数 = `acc_total / acc_per_node`（向上取整）。Ray 自身按 `STRICT_SPREAD` 或 `PACK` 决定 bundle 落到哪些物理节点。

**不再暴露 `accelerators_per_node` 给用户**，因为它现在 = `max(role.accelerator // role.nodes for role in layer 0)`，是确定的。

---

## 八、layer co-locate 风险与对策

| 风险                                     | 对策                                                                                          |
|------------------------------------------|-----------------------------------------------------------------------------------------------|
| 显存 / SM 真实争抢                       | 文档化为业务方自行保证；启动日志打印每张物理卡的 layer 占用列表                               |
| Ray 资源簿记和实际物理占用脱节           | layer ≥ 1 的 actor 显式声明 `num_gpus=0` + 注入 `CUDA_VISIBLE_DEVICES`（vLLM/SGLang 同样做法）|
| layer 之间 NCCL 通信组冲突               | 每个 role 独立的 MASTER_PORT；文档警告 layer co-locate 不建议两层都做密集 GPU 计算            |
| 同 layer 不同 role 切片不齐              | 校验阶段提示用户调整 replicas / nodes，必要时拆 layer                                         |
| 小数 accelerator 与整数同 layer 混用     | 直接禁掉：layer 0 整数；layer ≥ 1 整数小数都允许，但同 layer 内不混用（更明确）              |

---

## 九、不在本次范围

以下点暂不引入，留待将来需要时讨论：

- **跨节点小数 accelerator**：`nodes > 1` 时禁用小数
- **节点亲和（特定 role 钉死特定节点）**：未来通过 `node_selector` 引入，与 `label_selector` 区分
- **不同 group 之间的 layer co-locate**：layer 仅在 group 内部生效
- **layer 内多 role 自定义切片顺序**：固定按 yaml 出现顺序

---

## 十、迁移路径（实施时不实行 v1/v2 双版本兼容）

旧 yaml 出现以下任一字段即报错并指出对应新字段：

- `accelerators_per_node`、`num_nodes`、`cpus_per_node`、`group_replicas`（group 级）
- `resources`（roles 下的复数形式）、`replicas`（roles 顶层）、`placement`（任意形式）

错误信息中给出：
1. 字段在 yaml 中的具体位置（行号 / 路径）
2. 应替换为的 v2 字段名
3. 指向 `SCHEMA_V2.md` 的链接

理由：双版本并存会让校验逻辑复杂、推导规则歧义、用户难以排查错误。一刀切迁移在示例 yaml 数量很少（当前仅 3 个）、且都在仓库内的情况下成本可控。

### Global parameter feedback 的预取层级

`memory_manager.preload_feedback_tier` 可配置为 `l2`（默认，Host）或 `l3`（File）。
该设置由接收端 MM 执行，仅作用于 graph 判定为向上游的 global parameter feedback。
明确下游及同一参数的循环依赖优先注册的最高层；L1 空间不足时回退 L2。
冷层空间不足时复用 global_param 安全驱逐，不自动逐层改投；正在被引用、IO 中或不可安全丢弃的页不会强制释放。
配置层级必须实际注册，`l3` 还需配置对应 SSD 容量和路径。

```yaml
memory_manager:
  preload_feedback_tier: l3
```
