# Omni Flow 控制流节点通信与信号协议

## 1. 文档目的

本文介绍当前 `omni_flow.control_flow` 运行时中节点之间的通信协议，重点说明：

- 节点间通过什么对象传输数据和控制状态；
- `ARRIVED`、`SLOT_EOS`、`UNREACHABLE` 三种信号的准确语义；
- 直连节点、汇聚节点和 SLB 节点收到信号后的不同处理方式；
- multi-yield、菱形汇聚、Graph Call 出口、异常和取消场景的完整时序；
- 维护代码时必须保持的协议不变量。

本文描述的是当前代码实现，主要涉及：

- `runtime/transport.py`：消息结构、序列化和传输；
- `runtime/controller.py`：信号生成、发送、接收和传播；
- `runtime/bucket.py`：汇聚桶状态机；
- `runtime/slb_controller.py`：SLB 节点的激活排队和 group 落定；
- `runtime/activity.py`：GC 在飞状态、取消和最终状态归纳；
- `runtime/graph_call_api.py`：Graph Call 入口和业务结果出口；
- `graph/static_plan.py`：静态 slot、OR group 和控制边。

---

## 2. 总体模型

节点之间真正传输的统一对象是 `FrameMessage`。它同时承载：

1. 业务数据；
2. 控制信号；
3. 节点和 OR group 路由信息；
4. 汇聚桶的 slot 和 activation 信息；
5. SLB 保序信息；
6. 菱形路径上下文；
7. session 和用户元数据。

一次业务 `forward` 可以 yield 零帧、一帧或多帧。每次 yield 后，`NodeController` 都会遍历当前节点、当前 OR group 对应的所有静态 `CtrlEdge`，并对每条边给出明确结论：

- 字段完整命中：发送 `ARRIVED`；非累积桶通过 `arrived_implies_eos` 在同一帧原子提交 EOS，只有 multi-yield 同桶累积路径在耗尽时额外发送独立 `SLOT_EOS`；
- 当前帧未命中、但同一累积桶后续仍可能命中：只在发送端记录 pending，不发送网络帧；
- 已经可以确定该 slot 不会再产生有效数据：发送 `UNREACHABLE`。

核心原则是：

> 对需要落定的每条控制边，发送端必须维护数据到达、仍在等待或最终不可达中的一种明确状态；其中“仍在等待”是发送端本地中间态，不需要通知不会消费该状态的接收端，generator 耗尽时必须转为 `SLOT_EOS` 或 `UNREACHABLE`。

---

## 3. 静态图中的通信概念

### 3.1 NodeKey

`NodeKey` 是运行时节点的唯一名称，通常形如：

```text
role.interface.name
```

消息使用 `from_node` 和 `to_node` 指明发送者和接收者。

### 3.2 OR Group

一个节点可以声明多个输入 OR group，例如：

```text
input_0
input_1
wait_0
finish_0
```

同一个 OR group 内可能需要多个上游共同满足；不同 OR group 独立落定、独立触发。

Graph Call 节点同时具有两类身份：

- `input_*`：作为图的 source 身份；
- `wait_*`、`finish_*`：作为图的 sink 身份。

sink 身份的 group 在静态 `ctrl_edges` 中没有出边，因此到达 Graph Call 出口的消息不会重新触发 source 出站，避免形成反向回路。

### 3.3 CtrlEdge

`CtrlEdge` 是发送端在一次 yield 后需要检查的一条静态控制边，包含：

- producer；
- sink；
- sink OR group；
- slot ID；
- 该边要求的源字段集合。

字段命中使用全量包含关系：

\[
\text{full\_hit} \iff \text{src\_fields} \subseteq \text{output\_keys}
\]

不是只要存在字段交集就算命中。例如一条边要求 `{prefix_len, recompute_len}`，当前帧只有 `prefix_len` 时不能发送 `ARRIVED`。

### 3.4 Slot

每条进入汇聚节点的静态输入路径对应一个 `slot_id`。桶使用 slot 区分不同直接前驱路径的状态：

- 已收到的数据；
- 是否 EOS；
- 是否不可达；
### 3.5 Activation ID 与 Bucket ID

汇聚桶使用四元组标识：

\[
BucketId = (gc\_rid, owner\_node, or\_group, activation\_id)
\]

`activation_id` 由 controller 根据上游激活、yield 序号、下游节点和 OR group 计算。

普通路径会吸收当前 `producer_yield_idx`，使不同 yield 进入不同下游激活。菱形汇聚路径则使用继承的 diamond root 信息，使同一菱形请求的不同分支进入相同桶。

---

## 4. FrameMessage 消息结构

`FrameMessage` 的字段可分成以下几组。

### 4.1 GC 和图身份

| 字段 | 含义 |
| --- | --- |
| `gc_rid` | 一次 Graph Call 的唯一 ID |
| `graph_id` | 静态图 ID |

Transport 使用 `(gc_rid, to_node)` 查找本地 handler，以隔离不同 Graph Call 对同名节点的并发访问。

### 4.2 路由信息

| 字段 | 含义 |
| --- | --- |
| `from_node` | 发送节点 |
| `to_node` | 接收节点 |
| `or_group` | 接收节点的目标 OR group |
| `slot_id` | 目标 group 中的静态 slot |
| `edge_kind` | 边类型，如 `DATA_FORWARD`、`GC_WAIT`、`GC_FINISH` |

注意：静态图已经区分三种 edge kind，但当前 `_send_one()` 构造运行时消息时仍统一写入 `DATA_FORWARD`。Graph Call wait/finish 出口的运行时识别以 `StaticPlan.gc_sink_kind(node, group)` 为准，而不是依赖消息中的 `edge_kind`。

### 4.3 分桶信息

| 字段 | 含义 |
| --- | --- |
| `activation_id` | 下游激活或桶身份 |
| `producer_yield_idx` | 上游当前激活内的 yield 序号 |

`producer_yield_idx` 还用于桶内多帧排序。

### 4.4 控制信号

| 字段 | 含义 |
| --- | --- |
| `ctrl_kind` | `ARRIVED`、`SLOT_EOS` 或 `UNREACHABLE` |
| `arrived_implies_eos` | `ARRIVED` 是否同时原子提交当前 slot 的 EOS |
| `reason` | 仅 `UNREACHABLE` 使用 |
| `error_payload` | `reason=error` 时携带异常信息 |

### 4.5 保序信息

| 字段 | 含义 |
| --- | --- |
| `seq_id` | 分段保序序号，通常为 `(producer_node, sequence)` |
| `first_seq` | 当前序列段的首个序号 |

普通单帧节点透传入站序号；multi-yield 节点和 SLB 节点可以生成新的出站序号。

### 4.6 菱形和业务上下文

| 字段 | 含义 |
| --- | --- |
| `diamond_roots` | 沿路径继承的菱形根信息 |
| `payload` | 业务数据，仅 `ARRIVED` 正常携带 |
| `session_id` | session 身份 |
| `user_meta` | 用户元数据 |
| `framework_meta` | 框架元数据和内部传播标记 |

---

## 5. 四种节点间控制信号

## 5.1 ARRIVED

### 语义

`ARRIVED` 表示：

> 当前 yield 已完整产生这条边声明的全部字段，并随消息携带对应业务数据。

### 发送条件

当 `src_fields` 非空时：

\[
\text{src\_fields} \subseteq \text{output\_keys}
\]

当静态字段集合为空时，当前实现退化为“输出中存在任意字段即命中”。

### Payload

当 `src_fields` 非空时，payload 只保留该边所需的源字段：

```python
sub_payload = {
    key: output[key]
    for key in edge.src_fields & output.keys()
}
```

节点级 output name map 会在字段命中判断前完成，因此下游按重命名后的字段匹配。

当前实现有两个边界需要特别注意：

1. 当 `src_fields` 为空时，虽然“输出非空”会判定为命中，但上述交集仍为空，因此发出的 `ARRIVED` payload 也是空字典；静态注释中“未知源字段按 `dst_field` 兜底”的设想尚未在该发送路径落地。
2. `CtrlEdge` 同时保存了 `src_fields` 和 `dst_fields`，但 `_send_one()` 当前没有实现边级 `src_field -> dst_field` 重命名；目前真正生效的是节点级 output name map，边级源字段名和目标字段名不一致时不能假定框架会自动改名。

### 接收行为

直连节点收到 `ARRIVED`：

- 非 SLB 节点立即执行一次 forward；
- SLB 节点先生成 `ActivationReadyEvent`，按 seq 排队后执行 forward。

汇聚节点收到 `ARRIVED`：

- 将 `FramePayload` 追加到 `received_inputs[slot_id]`；
- 默认不把 ARRIVED 当作 slot 结束；
- 等待对应 `SLOT_EOS` 后再判断 slot 是否满足；
- 对 `activate_by_count` 桶，可在帧数达到阈值后直接触发，不必等待 EOS。

---

## 5.2 SLOT_EOS

### 语义

`SLOT_EOS` 表示：

> 对当前 activation 和 slot，上游不会再发送更多有效 `ARRIVED` 数据。

它是 slot 级的正常结束信号，本身不携带业务数据。

### 普通发送时机

对于不会再向同一桶追加 payload 的命中边，数据和 EOS 合并为一帧：

```text
ARRIVED(payload, arrived_implies_eos=true)
```

适用场景包括：

- 单 yield 进入汇聚桶；
- multi-yield 的每个 yield 被分到不同下游桶；
- 其他不会继续向同一桶追加 payload 的汇聚路径。

桶接收该帧时按原子顺序执行：

1. 追加 payload 到 `received_inputs[slot]`；
2. 将 slot 加入 `slot_eos`；
3. 执行一次 fire 判定。

因此不会出现独立 EOS 先于数据到达的顺序问题，也省掉一次 handler 调度或跨进程请求。

对于下游 `has_bucket=False` 的直连 group，同样只发送一帧，但不设置 EOS 标记：

```text
ARRIVED(payload, arrived_implies_eos=false)
```

因为直连节点、SLB 直连激活和无桶 Graph Call sink 都已经由 `ARRIVED` 完成处理。

普通 `ARRIVED(arrived_implies_eos=false)` 进入桶后继续等待独立 `SLOT_EOS`；该默认值也用于累积桶命中帧。

### 累积桶中的延迟 EOS

当同时满足以下条件时：

1. 当前节点是 multi-yield；
2. 下游是汇聚桶；
3. 当前节点的多个 yield 会进入同一个下游桶；

命中帧只发送 `ARRIVED`，将 `SLOT_EOS` 延迟到 generator 耗尽后统一补发。

原因是如果第一帧命中后立即发送 `SLOT_EOS`，桶可能提前 fire 并 tombstone，后续命中帧将被丢弃。

### 接收行为

直连节点正常情况下不接收 `SLOT_EOS`；若出现迟到帧则直接忽略，因为对应 `ARRIVED` 已经完成 forward 激活。

汇聚桶收到 `SLOT_EOS` 时：

1. 将 slot 加入 `slot_eos`；
2. 重新计算 slot 是否满足；
3. 重新检查桶是否可以 fire。

普通 slot 的满足条件是：

\[
slot\_satisfied = slot\_eos \land
required\_fields \subseteq received\_fields
\]

如果静态 required fields 为空，则退化为“slot 已 EOS 且至少收到一帧”。

---

## 5.3 本地 Pending

### 语义

逻辑上的 pending 状态表示：

> 当前 yield 没有完整命中这条边，但同一上游激活尚未结束，后续 yield 仍可能命中，而且后续帧会进入同一个累积桶。

它不携带部分业务数据，也不会改变接收端状态，因此只存在于发送端内存中，不对应任何网络信号。

### 唯一允许场景

本地 pending 严格限制为：

```text
multi-yield + 下游是同桶累积的汇聚边
```

以下场景不能进入 pending：

- 直连节点；
- 单 yield；
- 每次 yield 进入不同 activation 的分裂桶；
- 已经确定不会再有后续有效帧的场景。

### 为什么不能直接发送 UNREACHABLE

假设一个 pre-sink 连续产生三帧，前两帧缺字段，第三帧才完整命中，且三帧都进入同一个汇聚桶：

```text
yield 0: 缺字段
yield 1: 缺字段
yield 2: 完整命中
```

如果第一帧直接发送 `UNREACHABLE`，关键 slot 可能让桶立即进入 `DEAD`。第三帧随后到达时会被 tombstone 丢弃。因此前两帧必须保持 pending，不能提前给出最终不可达结论。

### 为什么 Pending 不发送

Pending 不创建桶、不增加 received/EOS/unreachable，也不触发 fire/DEAD。发送它会为每个残帧增加一次 `FrameMessage` 构造、序列化、网络往返和事件循环唤醒，却不提供状态机所需信息。

当前实现只在发送端的 `pending_edges` 集合记录 pending，并在判定该状态后立即返回：不计算本次不会使用的下游 activation ID，也不构造和复制 `diamond_roots`。

### Generator 耗尽后的收口

发送端记录：

- `pending_edges`：曾进入本地 pending 的边；
- `ever_arrived_edges`：发过 ARRIVED 的边。

generator 耗尽后，对：

\[
pending\_edges - ever\_arrived\_edges
\]

补发 `UNREACHABLE(empty)`。

如果某条边后来命中过，则不补 `UNREACHABLE`，而是在耗尽后补发延迟的 `SLOT_EOS`。

---

## 5.4 UNREACHABLE

### 语义

`UNREACHABLE` 表示：

> 当前 activation 下，这个 slot 已经得到最终负面结论，上游不会再为它提供有效数据。

它与 `SLOT_EOS` 都用于给出 slot 的最终状态。在无异常、无取消的正常发送流程中，两种结论分别是：

- `SLOT_EOS`：正常结束，之前有满足条件的数据；
- `UNREACHABLE`：无法正常提供该 slot 所需数据。

这不是接收端可以假定的绝对互斥条件：上游可能先发出部分 `ARRIVED`，随后发生 error/cancel 并对全部边发送 `UNREACHABLE`，网络中也可能出现迟到信号。桶对此有防御处理：已有数据后到达的 `UNREACHABLE` 会被忽略；先标记 unreachable 后又到达 `ARRIVED` 时，会撤销该 slot 的 unreachable 状态。对于“累积桶已经收到 ARRIVED、随后 error/cancel”的情况，当前忽略迟到 UNREACHABLE 的行为还意味着不能简单把它当成等价于正常 EOS，排查取消或异常收口问题时需要特别关注。

### Reason

| Reason | 含义 | 常见触发场景 |
| --- | --- | --- |
| `empty` | 当前路径没有有效输出 | 0 yield、字段未命中、全程 pending 后耗尽 |
| `error` | forward 抛异常 | generator 或发送流程异常 |
| `cancel` | GC 被取消 | 超时、调用者取消、前序 GC 被抢占 |
| `dead_propagate` | 上游桶 DEAD 后递归传播 | 关键依赖不可达导致当前节点无法运行 |

`error` 可以携带：

```python
{
    "traceback": "...",
    "error_msg": "ExceptionType: message",
}
```

### 发送场景

#### 0 yield

forward 没有产生任何帧时，向当前 group 的全部 `ctrl_edges` 发送：

```text
UNREACHABLE(empty)
```

#### 普通未命中

对于直连、单 yield、分裂桶，当前帧未完整命中某条边时立即发送：

```text
UNREACHABLE(empty)
```

#### 异常

`NodeController._run_forward()` 内层执行循环覆盖到的 generator 迭代以及后台 emit/出站发送异常，会向全部出边发送：

```text
UNREACHABLE(error, error_payload)
```

该转换并不覆盖 `_run_forward()` 中所有可能抛异常的位置。例如同步调用 `forward_fn(...)` 创建 generator、输入重命名等发生在内层异常转换块之前；这些异常可能直接逃出激活执行。`graph_call()` 最外层 `_drive_source()` 虽有兜底 `except Exception`，但目前只记录日志。因此，异常若发生在 controller 的 error 转换范围之外，不能保证一定生成 `UNREACHABLE(error)` 或业务侧 `GraphCallResult(kind="error")`。

#### 取消

GC 被取消时向全部出边发送：

```text
UNREACHABLE(cancel)
```

#### 桶 DEAD

汇聚桶进入 DEAD 后，当前节点不运行 forward，而是向下游传播：

```text
UNREACHABLE(dead_propagate/error/cancel)
```

### 直连节点接收行为

直连节点收到 `UNREACHABLE`：

1. 不运行 forward；
2. 如果节点是 SLB，向本地 SLB controller 提交 group DEAD 落定；
3. 沿本节点当前 group 的 `ctrl_edges` 继续传播 `UNREACHABLE`。

### 汇聚节点接收行为

桶收到 `UNREACHABLE` 后：

1. 将 slot 加入 `unreachable_inputs`；
2. 保存 reason 和 error payload；
3. 判断对应上游是否仍有其他 OR slot 可用；
4. 判断关键依赖是否已经完全不可达；
5. 决定继续等待、正常 fire 或进入 DEAD。

同一个上游节点可能通过多个 slot 提供 OR 替代路径，因此某一条 slot 不可达不等于整个上游不可达。只有该上游的全部候选 slot 都不可达且没有已收到数据时，才把该上游视为不可达。

### 迟到消息处理

- slot 已经收到数据后再收到 `UNREACHABLE`：忽略迟到的不可达信号；
- slot 被标记不可达后又收到 `ARRIVED`：普通桶会防御性撤销 unreachable；
- 桶已经 DONE 或 DEAD：Bucket ID 已进入 tombstone，迟到消息被丢弃。

### 循环图防回路

`UNREACHABLE` 传播时会在 `framework_meta` 中携带 `_unreachable_origin`。运行时使用：

```text
(origin, current_node, current_or_group)
```

做访问去重，防止不可达信号在循环图中无限传播。

---

## 6. 一次 yield 对每条边发送什么

| 场景 | 当前帧发送 | Generator 耗尽时 |
| --- | --- | --- |
| 完整命中，直连边（无桶） | `ARRIVED` | 无 |
| 完整命中，非累积桶边 | `ARRIVED(arrived_implies_eos=true)` | 无 |
| 完整命中，multi-yield 同桶累积边 | `ARRIVED` | 延迟发送 `SLOT_EOS` |
| 未命中，直连边 | `UNREACHABLE(empty)` | 无 |
| 未命中，单 yield | `UNREACHABLE(empty)` | 无 |
| 未命中，multi-yield 分裂桶 | `UNREACHABLE(empty)` | 无 |
| 未命中，multi-yield 同桶累积边 | 无网络帧；发送端记录 pending | 若全程未命中则补 `UNREACHABLE(empty)` |
| forward 0 yield | 无逐帧消息 | 全部边发送 `UNREACHABLE(empty)` |
| forward 异常 | 停止正常产出 | 全部边发送 `UNREACHABLE(error)` |
| GC 取消 | 停止正常产出 | 全部边发送 `UNREACHABLE(cancel)` |

---

## 7. 接收端分类处理

## 7.1 直连节点

直连节点没有 Bucket。

| 入站信号 | 行为 |
| --- | --- |
| `ARRIVED` | 立即 forward；SLB 节点先入激活队列 |
| `SLOT_EOS` | 忽略 |
| `UNREACHABLE` | 不 forward，向下游传播；SLB 节点提交 DEAD 落定 |

直连节点真正的 forward 激活信号只有 `ARRIVED`。

## 7.2 汇聚节点

汇聚节点通过 `BucketRegistry` 处理所有信号。

| 入站信号 | Bucket 操作 |
| --- | --- |
| `ARRIVED` | 向 `received_inputs[slot]` 追加数据 |
| `SLOT_EOS` | 将 slot 加入 `slot_eos`，检查 fire |
| `UNREACHABLE` | 将 slot 加入 `unreachable_inputs`，检查 fire 或 DEAD |

Bucket 的状态机为：

```text
WAITING ──依赖满足──► FIRING ──forward 和出站完成──► DONE
   │
   └──关键依赖完全不可达──────────────────────────► DEAD
```

`DONE` 和 `DEAD` 都会写入 tombstone。

## 7.3 Activate By Count / ABC Merge

声明 `activate_by_count` 的节点会把多个 inputs OR group 归一到合成 group：

```text
__abc__
```

并把 activation ID 归一为同一常量，使不同 group、不同上游 yield 落到同一个节点级桶中。

该桶按字段粒度和数量阈值判断是否 fire，而不是默认的 slot EOS 规则：

- 静态阈值：直接使用配置值；
- 动态阈值：由某个 count 字段在运行时解码；
- 阈值 `0`：可选字段，不阻塞；
- 阈值 `N >= 1`：对应字段累计至少 N 帧。

ABC merge 对 `empty` 和 `dead_propagate` 采用软不可达语义，因为不同激活后续仍可能为同一共享桶补来真实数据；`error` 和 `cancel` 属于硬不可达，可以导致桶 DEAD。

---

## 8. SLB 节点内部信号

SLB 节点除 Transport 上的四种信号外，还有两类进程内落定事件。它们不会序列化为 `FrameMessage`。

## 8.1 Fire 落定

直连 `ARRIVED` 或汇聚桶 fire 后，controller 创建 `ActivationReadyEvent`，主要包含：

- `seq_id`；
- `first_seq`；
- `or_group`；
- `run_fn`；
- `session_id`；
- `gc_rid`；
- 可选的 `seq_range`；
- 同 seq 内二级保序使用的 `src_yield_idx`。

事件通过 `submit_fire()` 进入 SLB 队列。

## 8.2 DEAD 落定

以下场景调用 `submit_group_dead()`：

- 直连 SLB group 收到 `UNREACHABLE`；
- SLB 汇聚 group 的桶进入 DEAD。

DEAD 落定表示这个 seq 下该 OR group 不会激活 forward。

## 8.3 推进条件

对于一个 seq，所有 OR group 都必须落定：

- 要么 fire；
- 要么 DEAD。

同时该 seq 的 fire 事件队列必须已经跑空，SLB 才会推进 `expected_next_seq`。

因此 `UNREACHABLE` 也是 SLB 保序协议的一部分。如果某条本应不可达的边静默不发信号，对应 group 无法 DEAD 落定，SLB 会一直等待。

---

## 9. Graph Call 入口与出口

## 9.1 入口

`graph_call()` 创建一个 driver 消息直接激活 source：

```text
from_node = __driver__
to_node = source_node
or_group = input_0
slot_id = __driver__
activation_id = root
ctrl_kind = ARRIVED
```

source forward 在后台运行，Graph Call 主协程同时消费结果队列并等待 GC idle。

## 9.2 Wait / Finish 出口

当 `FrameMessage` 到达 Graph Call 节点的 sink group 时，运行时通过 `StaticPlan.gc_sink_kind(node, group)` 判断：

- `GC_WAIT` 对应 `GraphCallResult(kind="wait")`；
- `GC_FINISH` 对应 `GraphCallResult(kind="finish")`。

Graph Call sink group 不运行本节点 forward，也没有下游 ctrl edges，因此传播到此结束。但结果进入队列前有两条路径：

1. **直连 sink group（`has_bucket=False`）**：每条 `ARRIVED` 到达后立即做出口 name map，并推入一条 result；
2. **汇聚 sink group（`has_bucket=True`）**：消息先进入 `BucketRegistry`，等该 group 的依赖满足并 fire 后，将各 slot 合并成一份 payload，再做出口 name map 并推入一条 result。

因此，并非到达 Graph Call sink group 的每条 `ARRIVED` 都会立即、逐条变成业务结果。汇聚出口以“桶 fire”为结果产生时机。两条路径都不进入 Graph Call 节点的 forward 或 SLB 激活队列。

## 9.3 Error 和系统 Finish

GC idle 后，`ActivityTracker` 根据所有记录过的 reason 决定最终状态，优先级为：

```text
cancel > error > empty/dead_propagate > normal
```

业务侧结果为：

| 最终状态 | GraphCallResult |
| --- | --- |
| error | `kind="error"`，携带 error payload |
| cancelled | `kind="error"`，`error_msg="cancelled"` |
| finish_empty | `kind="finish"`，携带 `__system_finish__` |
| finish_normal 且业务未发 finish | 框架补一个 `kind="finish"` |
| finish_normal 且业务已发 finish | 不重复补发 |

系统兜底 finish 的 payload 为：

```python
{"__system_finish__": []}
```

---

## 10. Transport 与跨进程协议

## 10.1 InMemoryTransport

同进程路径按 `(gc_rid, to_node)` 找到 handler，并直接：

```text
await handler(message)
```

发送返回时，下游入站处理已经完成。不同边的并发由 controller 的 `asyncio.gather()` 控制，包括逐 yield 数据发送、generator 耗尽后的多边 `SLOT_EOS`，以及 0-yield/error/cancel/DEAD 传播产生的多边 `UNREACHABLE`。因此 fan-out 的完成时间接近最慢单边耗时，而不是各边 RTT 之和。并发只发生在彼此独立的静态边之间；单边内部以及同一 multi-yield 数据流的 yield 顺序仍保持串行。

## 10.2 ZmqTransport

远端路径为：

```text
FrameMessage
    │
    ▼ frame_to_wire
JSON-compatible dict
    │
    ▼ /_omni_flow_ route
remote role
    │
    ▼ wire_to_frame
FrameMessage
    │
    ▼ local_deliver
NodeController.on_inbound
```

wire 使用单一扁平 schema。路由必填字段为 `gc_rid`、`graph_id`、`from_node`、`to_node`、`or_group`、`slot_id`、`activation_id`、`edge_kind`、`producer_yield_idx` 和 `ctrl_kind`。以下字段只在有值时编码：

- `arrived_implies_eos`；
- `reason`；
- `error_payload`；
- `seq_id`；
- `first_seq`；
- `diamond_roots`；
- `payload`；
- `session_id`、`user_meta`、`framework_meta`。

因此普通 `SLOT_EOS` 只携带路由骨架和 `ctrl_kind`，不会上线空 payload、值为 `null` 的保序字段或空 `diamond_roots`。

跨进程发送前，`AllocationInfo` 会转换为 `TensorMeta` 并序列化；接收端恢复后再进入本地内存处理流程。

`Transport` 接口将 `flush()` 定义为等待 pending send 完成的屏障，并注明 handler 应在 flush 后注销。当前节点 forward 会等待其发送流水线完成后再从 `ActivityTracker` 注销，但 `graph_call()` 最终清理 handler 前没有显式调用 `transport.flush()`。目前 `InMemoryTransport.send()` 是直接 await handler，`ZmqTransport.send()` 也会 await 本次本地投递或远端请求，因此正常发送调用链一般已收口；不过若未来 transport 引入真正的后台发送缓冲，必须在注销 handler 前补上显式 flush 屏障。

## 10.3 其他 ZMQ 路由

当前还定义了：

| 路由 | 用途 |
| --- | --- |
| `/_omni_flow_` | 控制流 FrameMessage |
| `/_graph_call_callback_` | 旧 Graph Call callback 兼容路径 |
| `/_timeline_dump_` | timeline 快照查询 |
| `/_timeline_ctrl_` | timeline profile 控制 |

后两类属于观测和控制面，不是节点业务数据依赖信号。

---

## 11. 典型时序

## 11.1 普通单帧链路

```text
graph_call driver
    │ ARRIVED(input)
    ▼
source.forward()
    │ yield output
    ├─ edge A 完整命中
    │     ├─ ARRIVED(payload) ──► downstream A
    │     └─ SLOT_EOS ─────────► downstream A
    │
    └─ edge B 未命中
          └─ UNREACHABLE(empty) ► downstream B
```

## 11.2 普通汇聚

```text
upstream A                     upstream B
    │ ARRIVED                      │ ARRIVED
    │ SLOT_EOS                     │ SLOT_EOS
    ▼                              ▼
slot A ──────────────────────── slot B
                │
                ▼
       Bucket dependencies ready
                │
                ▼
          sink.forward()
```

## 11.3 关键路径不可达

```text
upstream
    │ UNREACHABLE(empty/error/cancel)
    ▼
critical slot unreachable
    │
    ▼
Bucket DEAD
    │
    └─ UNREACHABLE(dead_propagate/error/cancel) ─► downstream
```

## 11.4 Multi-yield 同桶累积，后续帧命中

```text
pre-sink yield 0: 未命中 ── 本地记录 pending（无网络帧）
pre-sink yield 1: 命中   ── ARRIVED(payload 1) ► bucket
pre-sink yield 2: 命中   ── ARRIVED(payload 2) ► bucket
generator exhausted      ── SLOT_EOS ─────────► bucket
                                                   │
                                                   ▼
                                         bucket fire with
                                         payload 1 + payload 2
```

## 11.5 Multi-yield 同桶累积，全程未命中

```text
yield 0: 本地记录 pending（无网络帧）
    │
yield 1: 本地 pending（集合幂等写）
    │
generator exhausted
    │
    └─ UNREACHABLE(empty)
            │
            └─ bucket继续判断 fire 或 DEAD
```

## 11.6 SLB Group 落定

```text
seq N / group input_0 ── FIRE event ─┐
seq N / group input_1 ── DEAD event ─┼─ all groups settled
seq N / group input_2 ── FIRE event ─┘
                                         │
                          fire queue strictly serialized
                                         │
                                         ▼
                              expected_next_seq = N + 1
```

---

## 12. 协议不变量

维护控制流代码时，必须保持以下约束。

### 12.1 字段命中必须使用 subset

正确：

```python
edge.src_fields <= output.keys()
```

错误：

```python
bool(edge.src_fields & output.keys())
```

交集判断会用残缺输入误激活下游。

### 12.2 未命中必须有可收口状态

每次 yield 对每条需要落定的 `CtrlEdge` 必须执行以下一种操作：

- 发送 `ARRIVED`；或
- 仅对 multi-yield 同桶累积边记录本地 pending；或
- 发送 `UNREACHABLE`。

不能无记账地静默跳过。pending 边必须在 generator 耗尽时转为 `SLOT_EOS` 或 `UNREACHABLE`，否则下游桶或 SLB group 可能永久等待。

### 12.3 Pending 只能用于 multi-yield 同桶累积

普通直连边和分裂桶未命中必须立即发送 `UNREACHABLE`。扩大 pending 的使用范围会丢失不可达传播和 SLB DEAD 落定；把 pending 编码成网络帧只会增加开销，不改变接收端状态。

### 12.4 非累积桶必须原子提交 ARRIVED 与 EOS

非累积桶边必须发送 `ARRIVED(arrived_implies_eos=true)`，接收端先落数据、再标 EOS、最后判 fire。不得恢复成两个跨进程帧，也不得在追加数据前先判 EOS。直连边使用普通 ARRIVED，不需要 EOS。

### 12.5 累积桶的 EOS 必须延迟

multi-yield 同桶累积边在每次命中时只发 `ARRIVED`，generator 耗尽后才发 `SLOT_EOS`，否则桶可能首帧提前 fire。

### 12.6 全程 Pending 必须最终转为 UNREACHABLE

如果 generator 耗尽后某条累积边从未命中过，必须补 `UNREACHABLE(empty)`，否则桶无法收口。

### 12.7 Bucket 必须使用完整四元组路由

除 cancel sweep 等明确的批量操作外，消息到桶必须使用：

```text
(gc_rid, owner_node, or_group, activation_id)
```

不能只按节点或 activation 的部分字段查桶。

### 12.8 Activity 结束必须晚于所有出站帧

节点只有在 forward 和本激活的所有出站发送完成后才能从 `ActivityTracker` 注销。否则 GC 可能先被判断为 idle，而结果帧仍在路上。当前 `_run_forward()` 会先等待后台 emit task 完成，再注销 activity。

此外，`Transport.flush()` 是 transport 级 pending send 屏障。当前 Graph Call 清理 handler 前没有显式调用它，安全性依赖现有 transport 的 `send()` 本身会 await 完成；如果 transport 改为真正异步缓冲发送，必须保证 `flush()` 发生在 handler 注销之前。

### 12.9 Graph Call sink 不得重新触发 source 出站

Graph Call 的 `wait_*`、`finish_*` sink group 必须保持空 `ctrl_edges`，避免终点消息形成反向回路。

### 12.10 SLB 每个 Group 都必须落定

一个 seq 下每个 OR group 必须最终 fire 或 DEAD。缺少任意一种落定都会阻塞 `expected_next_seq` 推进。

---

## 13. 调试建议

遇到控制流 hang、提前 fire、乱序或结果缺失时，建议按以下顺序检查。

### 13.1 检查发送端逐边结论

对每次 yield，确认当前 group 的每条 `CtrlEdge` 是否都产生了：

- `ARRIVED`；
- 本地 pending（仅同桶累积边）；或
- `UNREACHABLE`。

### 13.2 检查字段全量命中

打印或检查：

```text
edge.src_fields
output.keys()
full_hit
```

避免部分字段误判为命中。

### 13.3 检查 Bucket ID

确认不同路径预期汇聚时是否具有相同：

```text
gc_rid
owner_node
or_group
activation_id
```

若 activation 不同，信号会进入不同桶，表现为每个桶都缺一部分 slot。

### 13.4 检查 SLOT_EOS

如果桶有 ARRIVED 但不 fire，检查对应 slot 是否收到 EOS，以及 required fields 是否被完整覆盖。

对于 multi-yield 累积桶，确认 EOS 是否在 generator 耗尽后补发，而不是永远缺失或首帧提前发送。

### 13.5 检查 Pending 收口

如果累积边一直未发送 ARRIVED，检查发送端 `pending_edges` 记账，并确认耗尽时是否：

- 后续命中并补发 EOS；或
- 全程未命中并补发 UNREACHABLE。

### 13.6 检查 DEAD 传播

桶 DEAD 后检查：

- reason 是否正确；
- error payload 是否保留；
- diamond roots 是否透传；
- SLB group 是否提交 DEAD；
- 下游是否收到 UNREACHABLE。

### 13.7 检查 SLB 落定集合

对于卡在某个 seq 的 SLB 队列，检查：

- `expected_next_seq`；
- `pending[seq]`；
- `settled_groups[seq]`；
- 静态 `total_or_groups`。

通常是某个未命中 group 没有收到 `UNREACHABLE`，导致 DEAD 未落定。

### 13.8 检查 Graph Call 结果出口

如果节点已执行但业务侧没有结果，检查：

- 消息是否到达正确的 wait/finish group；
- `StaticPlan.gc_sink_kind()` 是否能识别该 group；
- 该 sink group 是否有桶；若有，桶是否真正 fire 并生成合并结果；
- result queue 是否跨 loop 正确唤醒；
- GC idle 后 result queue 的残留项是否已排空。

---

## 14. 总结

当前控制流的节点通信可以概括为：

> 每个节点的每次 yield 都对所有相关静态控制边维护明确状态。字段完整命中时，直连边发送普通 `ARRIVED`，非累积桶边发送原子 `ARRIVED(arrived_implies_eos=true)`；只有 multi-yield 同桶累积路径才在耗尽时发送独立 `SLOT_EOS`。已经确定无法命中时使用 `UNREACHABLE`；只有 multi-yield 且后续帧进入同一累积桶时，才允许在发送端记录 pending，并在耗尽时给出最终结论，pending 不产生网络帧。汇聚节点使用这些信号推进 Bucket 状态机，SLB 节点使用 FIRE/DEAD 落定推进序列，Graph Call sink 再把终点 ARRIVED 转换为业务侧的 wait/finish 结果。

这套协议同时解决了：

- 数据和控制状态统一传输；
- 多分支汇聚；
- multi-yield 累积与分桶；
- 不可达递归传播；
- SLB 严格保序；
- Graph Call 流式结果和最终收口；
- 跨进程传输与 GC 隔离。
