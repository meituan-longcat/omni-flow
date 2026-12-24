# 自动 CPU 绑核（CPU Affinity）配置指南

本文说明通用的自动 CPU affinity 实现（适用于所有模型与 GPU/NPU 加速卡部署）。启动器会在每个物理节点上检测有效 cpuset、物理核、SMT sibling、CPU NUMA 节点以及加速卡 NUMA 节点（NVIDIA GPU 通过 `nvidia-smi` / sysfs，Ascend NPU 通过 `npu-smi` / sysfs），再按照 `resource.yaml` 中声明的权重生成 CPU-list。基础分配优先避免重叠，随后按 `reuse_factor` 扩大可用集合。迁移到 CPU 数量、NUMA 拓扑或容器 cpuset 不同的机器时，不再需要复制固定 CPU 编号。

## 1. 配置入口

### 1.1 YAML 百分比配置（默认）

百分比配置位于资源组的 `cpu_affinity`：

```yaml
cpu_affinity:
  enabled: true
  reserve_percent: 16.6666667
  reuse_factor: 2
  percentages:
    llm: 53.3333333
    memory_manager: 33.3333333
    entry: 13.3333334
  set_omp_num_threads: true
```

配置语义：

- `enabled`：是否启用自动规划；默认开启。显式设置 `false` 可关闭。
- `reserve_percent`：从节点有效物理核中为 Ray、Redis、日志和系统线程预留的比例，取值范围为 `[0, 100)`。
- `reuse_factor`：每个非预留物理核最多分给几个 Role/MM，默认 `2`；设为 `1` 恢复隔离优先。极少核不足以满足每个进程的最低需求时，最低需求优先，实际复用次数可能超过该值。
- `percentages`：可选。填写时必须列出本组全部 Role 和 Memory Manager，合计为 `100`。省略时，GPU Role 的初始权重为 `max(resource.cpu, 4 × max(resource.accelerator, 1))`，CPU Role 为 `max(resource.cpu, 1)`，Memory Manager 为本节点每张 GPU `2`；这些是分配权重，不是性能保证。
- `set_omp_num_threads`：默认开启。启用自动绑核时，`OMP_NUM_THREADS` 默认等于分到的物理核数。

线程变量分别读取各自的配置，启动环境中的非空值优先于角色配置。MKL、OpenBLAS 和 NumExpr 的线程数由各自的显式设置传入。等待策略默认 `PASSIVE`。关闭自动绑核或自动线程数时，角色仍使用显式线程数；未指定时由运行环境决定。

通过 SSH 手动创建外部 Ray 集群时，可用 `env -u SSH_CLIENT -u SSH2_CLIENT ray start ...` 启动节点，避免 Bash 在创建 worker 时重新读取 SSH 登录环境中的线程设置。launch 自建的 Ray 集群会自动处理。

显式配置 `percentages` 时必须逐一包含资源组内的所有 Role；如果配置了 Memory Manager，还必须包含固定键 `memory_manager`。单 LLM 示例的比例等价于原有 `LLM:MM:Entry = 8:5:2`。

同一模块在同一物理节点存在多个 replica/actor 时，该模块的百分比会在这些 actor 之间平均分配。由于最终分配单位是物理核，百分比换算结果采用确定性的整数配额算法：先取整数部分，再将余量分给当前获核最少的模块；可用物理核足够时，每个非零模块至少获得一个物理核。

Memory Manager 会访问本节点资源组的全部 GPU。它优先取得 CPU 核，并按各 GPU 所在 NUMA 节点的 GPU 数量分配；至少需要每张 GPU 对应一个物理核。不同进程可按 `reuse_factor` 复用核，但单个进程仍需为其 GPU 取得足够的本地物理核。

普通 GPU Role 如果在一个 actor 中使用多张卡，也按这些卡的 NUMA 分布取得 CPU 核，至少每张卡对应一个物理核。缺少 GPU NUMA 信息或本地核不足时启动报错；跨节点 Role 按各节点上的 GPU 子集分别计算。NUMA 限制留下的空闲核会优先补给当前获核最少且可使用该 NUMA 节点的进程。

启动器先按权重分配基础核，再在非预留核内扩展各进程的可用集合，优先选择复用次数较少的核。共处一个物理节点的资源组采用其中最小的 `reuse_factor`。复用扩大了进程可运行的 CPU 范围；多个进程同时满载时仍可能争用共享核。自动线程数按最终 CPU 集合设置，目标并发下应测量争用与延迟。

单机 PD 示例使用独立的模块百分比：

```yaml
cpu_affinity:
  enabled: true
  reserve_percent: 16.6666667
  percentages:
    llm: 34.7826087
    llm_prefill: 34.7826087
    memory_manager: 21.7391304
    entry: 8.6956522
```

该配置等价于 `llm:llm_prefill:mm:entry = 8:8:5:2`。

### 1.2 手动 CPU-list 覆盖

启动脚本仍支持以下环境变量：

| 环境变量 | 对应组件 | 建议用途 |
| --- | --- | --- |
| `OMNI_FLOW_LLM_CPU_AFFINITY` | LLM Ray Actor、SGLang 及其子进程/线程 | 手动覆盖自动生成的 LLM CPU-list |
| `OMNI_FLOW_MM_CPU_AFFINITY` | Memory Manager 子进程 | 手动覆盖 MM CPU-list |
| `OMNI_FLOW_ENTRY_CPU_AFFINITY` | Entry Ray Actor | 手动覆盖 Entry CPU-list |
| `OMNI_FLOW_LLM_OMP_NUM_THREADS` | LLM 的 OpenMP、MKL、OpenBLAS、NumExpr | 手动覆盖自动线程数 |

CPU-list 使用 Linux 格式：

```text
4-11
4-11,100-107
4,6,8,10
```

优先级为：

```text
resource.yaml 自动规划（默认）
    或 enabled: false 后使用显式 OMNI_FLOW_CPU_AFFINITY
```

自动规划开启时，显式非空的 Role 或 MM CPU-list 会报错，避免覆盖导致核重叠。需要手工 CPU-list 时先将本组 `enabled` 设为 `false`。同一物理节点上若还有本次启动的其他组，所有共处的组必须一致开启自动规划。自动规划按本次启动的全部资源组实例统一分核；其他独立启动的服务不在规划范围内。

`OMNI_FLOW_CPU_AFFINITY` 仍是 Role 和 MM 最终应用 affinity 的统一执行接口。自动百分比功能只是根据节点拓扑生成该变量，Role 初始化和 MM 子进程启动时仍通过该变量调用 Linux `sched_setaffinity`。

如需完全关闭自动绑核，应在资源 YAML 中设置：

```yaml
cpu_affinity:
  enabled: false
```

### 1.3 与 SGLang affinity 的关系

SGLang 的 `SGLANG_SET_CPU_AFFINITY` 现在默认开启。OmniFlow 先给 Role 及其子进程设置 CPU-list；SGLang 的 scheduler 再只在继承的 CPU-list 内，按物理核把 TP rank 分到不同 CPU 子集。物理核少于本地 rank 时才在这些 rank 间复用核。可显式设置 `SGLANG_SET_CPU_AFFINITY=0` 关闭 SGLang 内部的二次分配。

## 2. 配置前采集机器拓扑

### 2.1 查看当前进程允许使用的 CPU

容器或作业调度系统可能只开放宿主机 CPU 的一个子集。应优先以当前 shell 的有效 affinity/cpuset 为准：

```bash
taskset -pc $$
grep Cpus_allowed_list /proc/self/status
```

如果使用 cgroup v2，可进一步查看：

```bash
cat /sys/fs/cgroup/cpuset.cpus.effective
```

如果使用 cgroup v1，可尝试：

```bash
cat /sys/fs/cgroup/cpuset/cpuset.cpus
```

所有配置的 CPU ID 都必须位于有效 cpuset 内，否则进程会启动失败，或被内核裁剪成更小的集合。

### 2.2 查看 CPU、NUMA 和超线程关系

```bash
lscpu
lscpu -e=CPU,NODE,SOCKET,CORE,ONLINE
numactl --hardware
```

重点关注：

- `CPU`：配置文件使用的逻辑 CPU ID。
- `NODE`：CPU 所属 NUMA 节点。
- `CORE`：物理核编号；相同 `CORE`、`SOCKET` 的多个 CPU 是超线程 sibling。
- `Thread(s) per core`：是否启用 SMT/超线程。

也可以直接查看某个逻辑 CPU 的 sibling：

```bash
cat /sys/devices/system/cpu/cpu4/topology/thread_siblings_list
```

### 2.3 自动 NUMA 棋测与人工核对

自动探测由 Ray Remote Function 固定调度到 Placement Group 对应的物理节点执行，因此多机部署读取的是每台目标机器自己的 `/proc` 和 `/sys`，而不是 Driver 节点的拓扑。

CPU 侧检测流程：

1. 从 `/proc/self/cgroup` 定位 cgroup v1/v2 cpuset。
2. 优先读取 `cpuset.cpus.effective`，其次读取 `cpuset.cpus`；不可用时回退到 `sched_getaffinity(0)`。
3. 对每个有效逻辑 CPU 读取 `/sys/devices/system/cpu/cpuN/topology/physical_package_id` 和 `core_id`。
4. 通过 `/sys/devices/system/cpu/cpuN/nodeN` 获取 CPU NUMA 节点。
5. 相同 `(socket, core_id)` 的逻辑 CPU 合并为一个物理核，SMT sibling 始终分给同一模块。

NVIDIA GPU 侧检测流程：

1. 从 `/proc/driver/nvidia/gpus/*/information` 读取 `Device Minor` 和 `Bus Location`。
2. 使用 PCI BDF 读取 `/sys/bus/pci/devices/<BDF>/numa_node`。
3. 将 Ray 实际分配给 bundle 的物理 GPU ID 映射到 NUMA 节点。

检测不到 NUMA 或内核返回 `-1` 时记录为未知，规划仍会继续，但不保证 GPU 本地 NUMA 优先。当前 GPU NUMA 自动检测主要覆盖 NVIDIA；ROCm/NPU 未检测到设备 NUMA 时同样回退到无 NUMA 偏好的百分比分配。

### 2.4 人工查看 GPU 对应的 NUMA 节点

```bash
nvidia-smi topo -m
```

也可按 PCI 地址查询：

```bash
GPU_PCI=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader | head -n 1 | tr '[:upper:]' '[:lower:]')
cat "/sys/bus/pci/devices/0000:${GPU_PCI#00000000:}/numa_node"
```

不同驱动版本的 PCI 地址格式可能不同；若上述路径不存在，以 `nvidia-smi topo -m` 为准。LLM 和 Memory Manager 应尽量使用 GPU 本地 NUMA 节点上的 CPU，减少跨 NUMA 的内存访问和驱动提交延迟。

## 3. 分核原则

推荐按以下优先级分配：

1. **先满足 cpuset 限制**：不得使用当前容器不可见的 CPU。
2. **优先 GPU 本地 NUMA**：LLM、MM 尽量与 GPU 位于同一 NUMA 节点。
3. **基础分配优先隔离**：LLM、MM、Entry 先取得独立的核，再按复用倍数扩展集合。
4. **LLM 获得最多物理核**：通常分配可用物理核的 50%～75%。
5. **MM 保留独立核**：建议 2～5 个物理核；本例显式设置 MM 的 `omp_num_threads` 为 1，但其 RPC、ZMQ 和后台线程仍需要 CPU。
6. **Entry 保留独立核**：通常 1～2 个物理核足够；高并发或复杂预处理场景可增加。
7. **保留系统余量**：不要占满整个 cpuset，建议为 Ray、Redis、日志及系统线程保留至少 1～2 个物理核。
8. **成对处理超线程**：如果启用 SMT，优先把同一物理核的两个逻辑 CPU 分给同一组件，避免两个组件争抢同一物理核资源。

不要配置 `OMP_PROC_BIND` 和 `OMP_PLACES`。当前 SGLang/Ray 进程在设置它们后，可能把 scheduler、detokenizer 或 compile worker 的主线程进一步缩到单个物理核。进程级 `OMNI_FLOW_CPU_AFFINITY` 已经限定了允许使用的 CPU 范围。

## 4. 不同机器的配置方法

默认推荐保持 YAML 百分比配置，由启动器适配目标机器。以下固定 CPU ID 仅用于手动覆盖、问题定位和对照 benchmark，必须替换为目标机器 `lscpu -e` 和有效 cpuset 中的真实编号。

### 4.1 单路 CPU、不启用超线程

假设容器可用 CPU 为 `0-23`，GPU 位于同一 NUMA 节点：

- 系统/Ray/Redis：`0-1`
- LLM：`2-15`，14 个物理核
- MM：`16-20`，5 个物理核
- Entry：`21-22`，2 个物理核
- 预留：`23`

```bash
OMNI_FLOW_LLM_CPU_AFFINITY='2-15' \
OMNI_FLOW_MM_CPU_AFFINITY='16-20' \
OMNI_FLOW_ENTRY_CPU_AFFINITY='21-22' \
OMNI_FLOW_LLM_OMP_NUM_THREADS='14' \
bash omni_flow/examples/deepseek_v2_llm_only/start.sh
```

### 4.2 单路 CPU、启用超线程

假设物理核 `0-23` 的 sibling 分别是逻辑 CPU `48-71`，并且 `lscpu -e` 确认：

- `CPU 4` 与 `CPU 52` 属于同一物理核。
- `CPU 5` 与 `CPU 53` 属于同一物理核。
- 以此类推。

可以按物理核成对分配：

```bash
OMNI_FLOW_LLM_CPU_AFFINITY='4-15,52-63' \
OMNI_FLOW_MM_CPU_AFFINITY='16-20,64-68' \
OMNI_FLOW_ENTRY_CPU_AFFINITY='21-22,69-70' \
OMNI_FLOW_LLM_OMP_NUM_THREADS='12' \
bash omni_flow/examples/deepseek_v2_llm_only/start.sh
```

这里 LLM affinity 包含 24 个逻辑 CPU，但只对应 12 个物理核，因此 `OMNI_FLOW_LLM_OMP_NUM_THREADS` 初始值设为 12。可以再用 8、12、16 做 benchmark，选择 TTFT、TPOT 和吞吐综合最优的值。

不要仅根据 CPU 编号推断 sibling。例如 `0` 和 `48` 是否同核，必须通过 `lscpu -e` 或 `thread_siblings_list` 确认。

### 4.3 双路或多 NUMA 机器、单 GPU

假设 GPU 0 属于 NUMA node 1，node 1 可用 CPU 为 `32-63,96-127`，其中后半段是对应超线程：

```bash
OMNI_FLOW_LLM_CPU_AFFINITY='36-47,100-111' \
OMNI_FLOW_MM_CPU_AFFINITY='48-53,112-117' \
OMNI_FLOW_ENTRY_CPU_AFFINITY='54-55,118-119' \
OMNI_FLOW_LLM_OMP_NUM_THREADS='12' \
bash omni_flow/examples/deepseek_v2_llm_only/start.sh
```

避免把 LLM 放在 node 0、GPU 放在 node 1。若 GPU 本地 NUMA 的 CPU 数量不足，优先保证 LLM 和 MM 本地，Entry 可以放到其他 NUMA 节点，但需要通过 benchmark 验证首 token 回传是否受影响。

### 4.4 容器 cpuset 非连续

假设容器仅允许 `4-21,100-117`，并确认 `4`/`100`、`5`/`101` 等为 sibling。自动模式会直接检测该非连续 cpuset；如需复现历史 benchmark，可使用以下手动覆盖：

```bash
OMNI_FLOW_LLM_CPU_AFFINITY='4-11,100-107' \
OMNI_FLOW_MM_CPU_AFFINITY='12-16,108-112' \
OMNI_FLOW_ENTRY_CPU_AFFINITY='17-18,113-114' \
OMNI_FLOW_LLM_OMP_NUM_THREADS='8' \
bash omni_flow/examples/deepseek_v2_llm_only/start.sh
```

其中 `19-21,115-117` 留给 Ray、Redis 和系统线程。不要把该布局直接复制到 cpuset 或 sibling 关系不同的机器。

### 4.5 多 GPU、多副本或多资源组

自动规划按 Ray 物理 `node_id` 建立节点级规划域，并使用 Placement Group 探测到的实际物理 GPU ID：

- 每个 GPU Role 优先从其 GPU 所在 NUMA 节点取核。
- GPU Role 和 MM 优先分配，CPU-only Role 使用剩余核。
- 同一节点的模块和 actor 在基础分配时优先使用不同物理核，扩展后的集合可重叠。
- 同一模块在该节点有多个 actor 时，模块百分比在 actor 间平均分配。
- 一个跨节点 Role 在每个节点分别按该节点有效 cpuset 和 NUMA 拓扑规划。

因此自动模式无需为每个副本手写不同的 `OMNI_FLOW_CPU_AFFINITY`。如果使用全局环境变量手动覆盖同类 Role，则同类副本仍可能拿到相同 CPU-list；多副本场景优先使用自动百分比配置。

### 4.6 CPU 数量较少的机器

如果只有 8 个可用物理核，可从以下保守配置开始：

- LLM：4 个物理核
- MM：1～2 个物理核
- Entry：1 个物理核
- 系统/Ray/Redis：至少 1 个物理核

```bash
OMNI_FLOW_LLM_CPU_AFFINITY='1-4' \
OMNI_FLOW_MM_CPU_AFFINITY='5' \
OMNI_FLOW_ENTRY_CPU_AFFINITY='6' \
OMNI_FLOW_LLM_OMP_NUM_THREADS='4' \
bash omni_flow/examples/deepseek_v2_llm_only/start.sh
```

如果组件争用导致性能下降，可将 `reuse_factor` 调为 `1` 建立隔离基线，再逐步提高并比较延迟与吞吐。

## 5. 推荐配置流程

### 第一步：记录基线

不绑核运行同一组 benchmark，记录：

- TTFT avg/p50/p95/max
- TPOT avg/p50/p95
- E2E avg/p95
- request/s 和 output token/s

### 第二步：配置百分比

在 `resource.yaml` 中根据模块负载配置 `reserve_percent` 和 `percentages`。百分比总和必须为 `100`，初始建议保持示例中的原有比例。启动器会自动按照 GPU NUMA 和物理核 sibling 关系生成分区，并默认以实际获得的物理核数设置线程数。

### 第三步：启动并检查日志

```bash
LOG_FILE=/tmp/omniflow.log \
bash omni_flow/examples/deepseek_v2_llm_only/start.sh
```

需要对照固定 CPU-list 时，再通过环境变量进行手动覆盖。

检查配置是否生效：

```bash
grep -E 'Auto CPU affinity|CPU affinity|OMP_NUM_THREADS' /tmp/omniflow.log
```

规划日志包含模块、生成的 CPU-list、物理核数和关联 GPU，例如：

```text
Auto CPU affinity role:llm:0:0: cpus=... physical_cores=... gpus=[0]
```

成功日志应包含类似内容：

```text
role:llm CPU affinity applied to ... task(s): requested=... effective=...
memory_manager:... CPU affinity applied to ... task(s): requested=... effective=...
role:entry CPU affinity applied to ... task(s): requested=... effective=...
```

`requested` 和 `effective` 应完全一致。当前实现采用严格校验；如果内核或 cgroup 裁剪了 CPU 集合，组件会直接报错，而不是静默使用错误配置。

### 第四步：检查运行中进程和线程

先找到进程：

```bash
ps -eLo pid,tid,psr,comm,args | grep -E 'SglangBackend|scheduler|detokenizer|memory_manager|Entry' | grep -v grep
```

检查某个进程主线程的 affinity：

```bash
taskset -pc <PID>
grep Cpus_allowed_list /proc/<PID>/status
```

检查该进程所有线程：

```bash
for task in /proc/<PID>/task/*; do
    tid=${task##*/}
    printf 'tid=%s ' "$tid"
    grep Cpus_allowed_list "$task/status"
done
```

LLM 的 scheduler、detokenizer、compile worker 等子进程也应单独抽查。它们应继承 LLM affinity，而不是只允许单个逻辑 CPU。

### 第五步：扫描线程数

固定 affinity 后，优先扫描：

```text
OMNI_FLOW_LLM_OMP_NUM_THREADS = 物理核数的 0.5 倍、1 倍、1.5 倍
```

例如 LLM 获得 8 个物理核时测试 `4/8/12`。每组至少重复 3 次，使用中位数比较；不要根据单次结果决定配置。

## 6. 常见问题

### 6.1 启动时报 affinity 超出允许范围

症状通常包含 `cannot apply CPU affinity`、`Invalid argument` 或 `clamped by the kernel/cgroup`。

处理方法：

1. 重新执行 `taskset -pc $$` 和 `grep Cpus_allowed_list /proc/self/status`。
2. 确认所有 CPU ID 位于有效 cpuset。
3. 确认作业调度系统没有在启动后进一步修改 cpuset。
4. 不要沿用另一台机器的 CPU 编号。

### 6.2 绑核后 TTFT 变差

依次检查：

1. scheduler、detokenizer 是否被缩到单核。
2. 是否设置了 `OMP_PROC_BIND` 或 `OMP_PLACES`；如果设置，先移除。
3. LLM、MM、Entry 是否使用了重叠的物理核或 sibling。
4. LLM 是否跨 NUMA 访问 GPU。
5. `OMNI_FLOW_LLM_OMP_NUM_THREADS` 是否大于可用物理核数过多。
6. 是否给 MM/Entry 分核过少，导致请求排队或首 token 回传受阻。
7. 是否只跑了一次 benchmark；需要排除 GPU 温度、频率和系统负载波动。

### 6.3 TPOT 改善但 TTFT 长尾仍存在

这通常表示 decode 阶段的 CPU 调度竞争已经降低，但 prefill 排队、MM RPC、Entry 调度或 GPU batch 调度仍有偶发等待。应增加分阶段计时，并重点观察 p95/p99，而不是继续盲目增加 CPU 核。

### 6.4 是否应该使用全部超线程

不一定。推荐对比两种方案：

- 只使用每个物理核的一个逻辑 CPU。
- 同时使用每个物理核的两个 sibling，但 `OMP_NUM_THREADS` 仍按物理核数设置。

LLM 推理中部分 CPU 工作负载能从 SMT 获益，部分则会因共享执行资源退化，必须以目标并发下的 benchmark 为准。

## 7. 上线前检查清单

- [ ] `cpu_affinity.enabled` 已按预期开启或关闭。
- [ ] `percentages` 覆盖所有 Role 及 `memory_manager`，且总和为 `100`。
- [ ] `reserve_percent` 为 Ray、Redis 和系统线程保留了足够余量。
- [ ] CPU ID 全部位于容器/作业有效 cpuset 内。
- [ ] 已用 `lscpu -e` 确认物理核和超线程 sibling，而非根据编号猜测。
- [ ] LLM/MM 尽量与 GPU 位于同一 NUMA 节点。
- [ ] 检查 LLM、MM、Entry 的核复用次数符合 `reuse_factor`；最低核需求超出容量时检查超额复用。
- [ ] 给 Ray、Redis 和系统线程保留了 CPU。
- [ ] 已核对 `OMP_NUM_THREADS` 的实际值与角色可用的逻辑 CPU 数或显式配置。
- [ ] 未设置 `OMP_PROC_BIND` 和 `OMP_PLACES`。
- [ ] 日志中的 `requested` 与 `effective` affinity 一致。
- [ ] 已检查 SGLang 子进程和所有线程的 affinity。
- [ ] 至少重复 3 次 benchmark，并比较 TTFT、TPOT、E2E 和吞吐的中位数与长尾。
