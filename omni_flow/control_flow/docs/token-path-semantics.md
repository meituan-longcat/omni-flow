# Token Path + 前缀匹配新控制流实现设计

状态：迁移保留的协议语义设计；旧 Python 文件和类名仅用于解释历史。
当前实现：`omni_flow/control_flow_rust`；运行时边界以本目录上级 README 和 Rust 代码为准。
协议版本：token-path/v1

## 1. 文档目标与规则优先级

本文是新控制流的可执行实现规范。实现者应能够直接依据本文拆分模块、定义数据结构、实现状态机并编写测试，无需再自行选择核心语义。

规则来源及优先级如下：

1. /home/dongjingfu/code/sequence-dependency-semantics.md 是 token path、前缀分桶、路径折叠、普通桶、直连桶、ABC 和嵌套顺序的最高语义依据。
2. /home/dongjingfu/code/一些重构的要求.txt 补充显式前驱链、信号边界、SYSTEM_FINISH、兼容能力和禁止首帧缓存等要求。
3. /home/dongjingfu/code/cancel.txt 补充 session / GC 两级取消、接口 hook 和 Redis 路由要求。
4. commit `78b91d83133de7f12c80e80259079616d4009694` 是落实上述需求时取消、错误终态和公开结果行为的迁移兼容基线；它不替代前三项需求来源。
5. 切换前的旧 control_flow 实现只用于迁移上述文档没有重新定义的功能；当前 omni_flow/control_flow 已是新实现。
6. 新 token-path 内部语义与旧内部实现冲突时，新语义优先；公开取消与终态行为冲突时，以第 11—19 节的现行基线为准。

本次已按完整替换方式完成切换：

- omni_flow/control_flow 是唯一正式实现，不得依赖已删除的旧 runtime 桶、controller、activity 或 SLB 实现。
- 公开 import path 保持 omni_flow.control_flow 不变。
- 不保留运行时双引擎、按请求切换开关或新旧 wire protocol 互转层。
- 集群升级、灰度和回滚均以一套图涉及的完整角色集合为单位，禁止一个 GC 混用新旧协议。
- 集群测试命令行仍接受历史选项 `--run-control-flow-v2-cluster`；它只是测试开关的兼容拼写，不表示存在第二套运行时。

### 1.1 现行基线覆盖

以下规则覆盖本文历史版本中的任何相反表述：

- 终态仲裁为 `cancel > error > empty/normal`，不是 first-writer-wins。
- 成功和空完成以唯一、最后的 SYSTEM_FINISH 封口。
- 失败和取消以唯一、最后的 ERROR 结果封口，不再发送 SYSTEM_FINISH；取消 ERROR 带 `cancelled=true` 和非空 reason。
- forward exception 的首个结构化 payload 至少包含 exception_type、message、error_msg 和 traceback，并由远端参与者送达结果 owner；后续错误不得覆盖首错。
- 取消沿基线 Redis active-GC-ID、tombstone 和 active-interface endpoint 协议执行；不存在 durable cancel outbox、participant registry 或独立 CancelEnvelope 数据面。
- `cancel_pre_call` 只有在前序取消已完成或前序已自然消失时才允许新请求 admission；PARTIAL、控制面失败和非空 failures 都必须阻止 admission。

## 2. 总体架构

新控制流按以下职责拆分：

- graph/compiler：保留 DSL 和 GraphParser，对图进行字段敏感编译，生成 GroupPlan、JoinScope、路由 matcher、order lane 和 target slice。
- protocol：定义 RequestKey、PathToken、TokenPath、数据事件、落定事件、lease 事件、结果事件和 wire codec。
- runtime：实现单线程 reducer、前驱账本、contribution、普通桶、ABC、SLB、activation、活动账本和 GC 生命周期。
- transport：迁移 InMemory、ZMQ、IPC、HTTP handler、TensorMeta 编解码和跨角色 callback。
- roles：实现 RoleImpl、EntryImpl、取消 receipt/context/hook、Redis endpoint 协调、环境配置、启动停止、健康检查、图调用 facade 和结果兼容。
- discovery、batching、timeline：迁移现有能力，只适配新的 RequestKey、事件协议和生命周期。

控制流的数据流如下：

    DSL
      -> 字段敏感静态编译
      -> CompiledGraph / JoinScope / OrderLane
      -> GraphCallHandle
      -> DataEvent / Settlement / LeaseEvent
      -> NodeRuntime Reducer
      -> Direct、Prefix Bucket 或 ABC
      -> SLB Gate（仅 SessionLoadBalance）
      -> forward
      -> ResultEnvelope
      -> terminal result（成功为 SYSTEM_FINISH，失败/取消为 ERROR）

静态图仍决定消息发给谁；token path 只负责表达业务因果身份、分桶和路径折叠，绝不能参与服务发现或路由选择。

## 3. 身份模型

### 3.1 请求身份

所有内部状态必须使用组合身份：

    @dataclass(frozen=True)
    class RequestKey:
        session_id: str
        gc_id: str

约束：

- 禁止用裸 gc_id 作为跨 session 的全局键。
- `RequestMeta`、`GraphCallResult`、wire payload 与内部 `RequestKey` 统一使用 `gc_id`。
- 调用者可以提供 gc_id；未提供时由 entry 生成 UUID4。
- 同一 session 下，在 GC tombstone 有效期内禁止复用相同 gc_id。
- 不同 session 可以使用相同 gc_id，因为完整身份始终是 RequestKey。
- 对齐老控制流，RequestKey 是 Graph Call 的唯一调用身份；框架不复制、序列化或比较完整 input_params/user_meta。相同 RequestKey 的并发创建由 single-flight 合并，首次调用的输入生效；Role 入口仍拒绝重复的活动 RequestKey。
- single-flight 仍校验 origin/remote 模式、graph_id、graph_call 和远端 owner role，结构身份冲突必须报错；它不校验业务输入内容是否相同。

### 3.2 Activation、Event 和 Delivery

三个身份必须分开：

- activation_id：一次节点执行或一次桶 fire。
- event_id：一次业务 yield 产生的逻辑事件。
- delivery_id：该逻辑事件面向一个实际下游 group、slot、分支或 Broadcast 实例的投递。

同一次 yield 发往多个 group 或分支时：

- 共享同一个 event_id 和 PathToken。
- 每个目标拥有不同 delivery_id。
- 各 delivery 互为并列，不因发送调用的先后顺序建立前驱。

ID 使用包含 protocol version 的 canonical serialization 和 BLAKE2b 128-bit digest：

    direct activation id =
        H(version, request, sink, group, trigger delivery)

    prefix activation id =
        H(version, complete bucket key)

    abc activation id =
        H(version, request, node, "ABC")

    event id =
        H(version, activation id, node, yield ordinal)

    delivery id =
        H(version, event id, route id, target, group, slot, broadcast ordinal)

消息身份标识一次逻辑投递，不提供已完成消息的 replay 缓存：

- 仅明确未准入的 Busy 响应允许原消息再次尝试；超时、通信错误及业务失败直接返回错误。
- transport 的 `(RequestKey, family, message_id)` 只保护正在执行的物理投递，重复的活跃身份被拒绝；完成后删除记录。runtime 保留因果顺序、activation 唯一性及终态检查，不缓存业务 payload 或 handler 返回值。
- 每次新的资源 fence 通知使用独立序号；状态相同也必须等待本次真实资源排空。
- 业务 forward 在 worker 崩溃后的 exactly-once 不在本次范围；worker 崩溃时 GC 失败，不做持久 activation journal。

## 4. Token Path 模型

### 4.1 Token 定义

    @dataclass(frozen=True)
    class PathToken:
        node_key: str
        activation_id: str
        yield_ordinal: int
        event_id: str

    TokenPath = tuple[PathToken, ...]

规则：

- graph-call 入口从空路径开始，不增加一个所有消息共有的虚拟 entry token。否则 ABC 在同一 GC 内永远不可能得到空 LCP。
- 每个实际执行节点每 yield 一帧，都在完整上游路径末尾追加自己的 PathToken。
- 普通直连节点也追加，不能只记录当前 root 和 sink。
- yield_ordinal 从一次 activation 的 0 开始，只用于标识同 activation 的 yield 和路径显示。
- yield_ordinal 不能代替显式 predecessor，不能根据编号缺口推断前驱是否存在或已完成。
- Token 相等按完整结构比较，不能把显示字符串 A0 当作全局身份。
- LCP 按完整 Token 逐层比较，禁止字符串前缀匹配。

### 4.2 路径变换

direct 节点：

    output_path = inbound_path + self_token

普通 prefix bucket 或 ABC fire：

    fold_prefix = LCP(all actually selected input paths)
    output_path = fold_prefix + self_token

如果 sink activation yield 多帧：

    output_path[i] = fold_prefix + sink_token(i)

同一 activation 的每一帧都从相同 fold_prefix 出发，不把上一帧的 sink token 继续串到下一帧后面。

如果参与 ABC 的消息完全没有公共前缀，fold_prefix 为空，输出路径只包含 ABC 节点自己的 token。

## 5. 字段敏感静态编译

### 5.1 Activation-port graph

GraphParser 输出后，编译器建立字段敏感的 activation-port graph。顶点至少区分：

    (graph id, node key, input group)

边必须保留：

- source node、target node；
- 输入 group 和 slot；
- 字段 provider；
- input/output name map、name_map_pairs；
- wait/finish name map；
- passthrough；
- graph-call 边界；
- load balance、batching、global parameters、config；
- wait sink、finish sink 和普通数据 sink 身份。

多图 gid、RoleRef、GlobalParametersRef 和 nested graph-call 必须参与 NodeKey 的命名空间，避免不同图同名节点冲突。

### 5.2 GroupPlan

每个输入 group 编译为：

    GroupPlan
      kind: DIRECT | PREFIX_JOIN | ABC
      owner_node
      group_id
      requirement_expr
      slots
      output_routes
      join_scope          # 仅 PREFIX_JOIN
      ordered             # owner 是否 SessionLoadBalance

分类：

- DIRECT：单个 DataEvent 自身能够完整覆盖 group 所需字段。
- PREFIX_JOIN：合法触发需要多个因果分支、slot 或多帧 contribution。
- ABC：节点声明 activate_by_count，所有普通输入 group 归一为一个节点级 per-GC 桶。

ABC 只归一普通数据输入。graph-call 的 wait_outputs、finish_flags 等结果 sink 不被隐式并入。

### 5.3 JoinScope 推导

普通 PREFIX_JOIN 的 JoinScope 至少包含：

    JoinScope
      scope_id
      owner_node
      group_id
      anchor_port
      slot_specs
      path_matcher_by_slot
      target_slice_by_slot
      order_lane
      ordered

编译算法：

1. 先按 group 和字段 provider 圈定合法 slot，不把隐式 root 当作业务输入。
2. 图中存在环时，先计算 SCC condensation DAG。
3. 在各 slot producer 的反向切片上计算最近公共 dominator。
4. 唯一的最近公共 dominator 是 anchor_port，即该 group 的 root occurrence。
5. 为每个 slot 编译从 producer 反向到 anchor 的路径自动机。
6. 运行期 matcher 从 TokenPath 右向左寻找后缀可被自动机接受的 anchor token。
7. 循环中同一 node 可重复出现，必须取当前因果路径最右侧的合法 anchor occurrence。
8. 编译从 anchor 到各 slot contribution commit 点的 target slice，供 causal lease 传播。
9. 对 join 的路径折叠做符号分析：上游 join fire 后，本 join 需要的 anchor 必须仍然可定位。
10. ABC 可能折掉所有旧前缀；若后续普通 join 依赖 ABC 之前已折掉的 anchor，编译失败。

本次不增加 join_root 或 join_scope DSL：

- 编译器必须自动推导。
- 无法唯一推导时静态拒绝图。
- 错误必须列出 sink、group、provider、候选 anchor 和导致歧义的代表路径。
- 禁止退化到 GC 根、第一条到达消息或其它启发式策略。
- 所有当前生产图必须通过该编译检查，否则不得切换。

## 6. 普通分桶：occurrence prefix 与 fold prefix

在线运行时不能直接用第一条消息的 path 或当前 LCP 作为 live bucket key，因为单条消息无法知道未来兄弟路径。必须区分：

- occurrence_prefix：第一条消息即可稳定确定，用于选择 occurrence bucket。
- fold_prefix：fire 时对所有实际参与 DataEvent 求 LCP，用于输出路径。

入桶顺序固定如下：

1. 根据静态边选择 sink、group、slot。
2. 应用 DSL 字段映射。
3. 先限制到该 group 命中的字段。
4. 通过 slot matcher 在完整 path 中定位 anchor。
5. 计算：

    occurrence_prefix = path[:anchor_index + 1]
    occurrence_key = H(scope_id, occurrence_prefix)

    BucketKey = (
        RequestKey,
        owner_node,
        group_id,
        occurrence_key,
    )

6. 按 BucketKey 和 slot 写入 contribution。
7. fire 时重新对全部实际参与路径计算 fold_prefix。

普通 join 必须验证 occurrence_prefix 是所有参与路径的前缀。验证失败表示静态计划或 wire 数据损坏，必须失败 GC，不能把消息转移到更短前缀桶。

## 7. 三类 group 的运行语义

### 7.1 DIRECT

- 一帧完整覆盖 group 时立即建立 activation。
- 禁止等 generator 第二帧或结束信号。
- 一帧只命中部分字段时，该 group 对这帧记为 SKIPPED。
- 局部字段不保存，不能与下一帧拼接。
- 同一帧完整命中多个 direct group 时，各 group 独立激活。
- 同一帧也可以同时进入另一个 PREFIX_JOIN group，某 group 的 fire 不消费其它 group 的 contribution。
- 非 SLB direct 不强制按 predecessor 顺序执行。

### 7.2 PREFIX_JOIN contribution

ContributionKey 为：

    (BucketKey, slot_id)

contribution 的边界不是上游 activation。以下两类数据都必须在同一个 root occurrence 和 slot 中累积：

- 同一次上游 activation 连续 yield 多帧；
- 上游被内层多个 occurrence 激活多次，每次各 yield 一帧。

保存规则：

- 每个命中帧保存完整 event/delivery 身份、PathToken、命中字段、业务顺序和 meta。
- 同一字段只有一个值时继续向 forward 传 scalar。
- 同一字段出现多个值时，按业务顺序传 list[value]。
- 不覆盖、不去重、不递归展开业务 list。
- 内部始终保留逐帧 ContributionRecord，而不是只保存 merge 后的 dict。
- 已有 TensorMeta 和 ABC tensor-list 的兼容展开由明确适配器处理，不能通过通用类型猜测改变普通字段。

普通桶状态：

    COLLECTING
      -> READY
      -> IMPOSSIBLE

    READY
      -> ORDER_WAIT        # 仅 SLB
      -> RUNNING
      -> DONE

    IMPOSSIBLE
      -> DONE

规则：

- 只要某个相关 RootLease 未 resolved，桶就不能 fire，即使当前字段已经齐全。
- 全部相关 RootLease resolved 后再计算 requirement_expr。
- 字段满足进入 READY。
- 所有可能 provider 都已关闭但字段不足，进入 IMPOSSIBLE。
- IMPOSSIBLE 不调用业务 forward，但必须落定 order event 并让下游相关 lease 正常关闭。
- RootLease resolved 后出现新的非重复 DataEvent 是协议错误。

### 7.3 ABC

ABC 桶身份固定为：

    (RequestKey, owner_node, "ABC")

语义：

- 跨该节点全部普通输入 group。
- 跨全部 root occurrence。
- 不按 occurrence prefix 分桶。
- 每个 GC 最多 fire 一次。
- fire 后保留 DONE tombstone，迟到帧和重试只成功返回，不再次 forward。

threshold：

- 支持静态 int 和现有 Dependency 动态 count。
- 支持 0、1、N。
- 0 表示该 trigger 可选，不需要 DataEvent。
- 负数静态报错。
- 同一动态 count 的重复值必须一致；冲突值使 GC 失败。

计数和选择：

- 以映射后的 trigger field 计数。
- 同一逻辑事件经多个 group facet 到达时，以 (event_id, trigger_field) 去重。
- 同一事件可分别贡献不同 trigger field。
- 每个字段选择最先完成 contribution commit 的 N 个不同事件。
- 已满足字段在等待其它字段期间收到的超额事件不进入本次 payload 和 LCP。
- 所有字段满足时立即 fire，不等待 scope closure。
- 最终参与事件是各字段被选事件的去重并集。

ABC 排序：

- 比较 TokenPath 的 node 结构和 ordinal。
- node 结构一致时，从最外层开始找第一个不同 token，按该层 ordinal 排序。
- 路径在某层 node 不同或一条缺少该层时，两者不可比较。
- 使用 arrival index 作为稳定拓扑排序的 tie-break。
- 禁止实现把“不可比较时返回相等/到达序”混入普通 comparator，因为可能破坏传递性。

ABC fire：

    selected = union(first N events for every trigger field)
    ordered = stable_topological_sort(selected)
    fold_prefix = LCP(path of every selected event)
    activation_input = merge selected values
    output_path = fold_prefix + abc_node_token

## 8. Causal lease DAG：替代 SLOT_EOS

### 8.1 原因

一次 generator 耗尽不能代表下游 slot contribution 结束。

例如外层 C0 下，D yield D0、D1，D0 和 D1 分别激活 H。H(D0) 和 H(D1) 是两次 H activation，但从外层 J 看仍是同一个 C0 occurrence、同一个 H slot contribution。若按单次 H activation 发送 SLOT_EOS，J 会提前 fire。

#### 8.1.1 与旧分布式执行的边界

旧控制流并非不支持分布式执行。`5690fc8^` 中的 `runtime/transport.py:368-397,504-580` 已通过 ZMQ 把节点帧发到其他 Role 进程，`roles/role.py:1186-1393` 会在远端按 `gc_id` 懒建 `GraphCallContext` 并投递本地节点。旧 Hunyuan 在健康路径上能稳定运行，主要依赖以下同步反压链：

- 发送方 `await send_request`，远端 handler 再 `await local_deliver`；
- bucket fire、forward 和后续远端发送保持在同一条 await 链中；
- 节点 activity 在 forward 前注册，在所有下游发送和结果入队 drain 后才注销。

因此入口本地 activity 通常会被整条远程调用链间接持有。但这不是全局完成账本：旧 `ActivityTracker` 明确是“一进程一个”（`runtime/activity.py:40-61`），入口只等本地 `wait_gc_idle`（`runtime/graph_call_api.py:150-223`），worker 也不能直接知道整个 Graph Call 何时结束（`roles/role.py:1388-1392`）。当 transport ACK 只表示入站、handler 异步入队后返回、发生重试/失联，或远端仍持有资源时，这个隐式条件不再能证明全图落定。

本实现不把 contribution lease DAG 用作 Graph Call 的完成协议。lease 只负责 token-path 前缀桶自身的 contribution closure，不能决定 SYSTEM_FINISH。RPC 成功返回表示接收端已接管资源并把输入/派生工作登记到请求，而不是下游工作树计算完成。每个进程的 activation activity 覆盖自身 forward、数据接管发送及 completion/尾 settlement；后继 activation 独立受管运行。Owner 在本地 activity 清空后仍须等待独立的因果工作账本与必要结果提交，不得把本地 idle 当成全图完成。

远端 context 在资源接管并完成 admission 后成功返回。资源按本地资源域回收；入站、排队/运行任务及 reducer 暂存输入均保护资源。动态 batch 持有成员请求资源和 media lease，直到 backend 与输出引用移交完成；新入站等待上一 MM 释放 epoch。远端连续本地静默后按 `__OMNI_FLOW_REMOTE_CONTEXT_IDLE_TTL_SEC__`（默认 30 秒）retire，这不代表全图完成。

迁移边界如下：

- **可复用纪律**：保留“业务执行前 acquire activity，所有 send/receive、结果 callback 和资源 cleanup 完成后 release”的 drain 纪律；保留最后业务结果入队屏障，防止终结帧超车。新实现必须用 `ActivityLedger` 事件驱动落地，不复用旧 20ms 轮询。
- **可复用外壳**：ZMQ/IPC server、origin 回程、MemoryManager copy/release 及远端懒建 dispatcher 可做 `RequestKey + typed message + lifecycle` 薄适配。
- **禁止迁移协议**：`FrameMessage.ctrl_kind`、`ARRIVED`、`SLOT_EOS`、`arrived_implies_eos` 及基于它们的 bucket closure 不得进入 token-path/v1。它们只能作为历史 race 与回归场景的参考。
- **完成门禁**：任意 parent SEAL 冻结 child 集合前，仍必须与该 parent 的所有已开始 child 注册线性化，这是桶 contribution 的局部正确性要求。注册原子并入携带完整 child 集合的 SEAL，并生成完整 lease DAG。最终 ERROR 或成功 SYSTEM_FINISH 由本地受管工作、独立跨进程工作结算和结果入队共同门禁；远端 context 的 TTL 资源回收不阻塞公开终态。

### 8.2 Lease 模型

每个 JoinScope、occurrence、slot 创建 RootLease：

    ScopeInstance = (scope_id, occurrence_key)
    RootLease = H(ScopeInstance, slot_id)

    LeaseState:
      OPEN -> SEALED -> RESOLVED

每个 activation、内部 bucket 或消息处理单元可以成为 lease holder。

规则：

- holder 产生可能继续到达目标 slot 的子工作前，必须先在 holder 本地原子注册 child lease。
- parent LeaseSeal 原子携带排序后的完整 `child_ids`；协议不再发送或接收独立 LeaseDeclare。这只合并消息，不能删除 root/child、改变 ID、target slice 或 closure 条件。
- holder 结束时发送不可变 LeaseSeal。
- LeaseSeal 包含排序、无重复的完整 `child_ids` 和 outcome；FAILED 必须附带 reason。
- child seal 可以先于 parent seal 到达，parent seal 也可以先于部分 child seal 到达；接收端必须支持两种顺序。
- 只有完整 `child_ids` 中的所有 child resolved，parent 才能 resolved。
- 重复的相同 seal 幂等；同一 `seal_id` 的冲突内容为协议错误。
- 同一 target、同一时点已经需要发送的多个 seal 可以放入 LeaseSealBatch。batch 合并 codec、dispatch 和 ACK；接收端按 batch 原顺序逐个 reduce 并登记派生 action，但不等待其下游计算。必要的 wait/finish 发布顺序和 activation-settled 屏障必须显式保持，不能借助递归 ACK。

target slice 在目标 slot 的 contribution commit 点终止，不包含目标 bucket 自己，避免闭合依赖反向等待自身。

### 8.3 Anchor 与非 anchor 生命周期

- root C 的一次 yield C0 会立即创建独立 ScopeInstance。
- C0 的本地 holder 在为 C0 的所有 fanout 声明 child 后即可 seal，不等待 C generator 是否还会 yield C1。
- 因此 C0 的分支完成后可以先 fire，C1 不阻塞 C0。
- 非 anchor activation 的 holder 覆盖该 activation 完整 generator 生命周期。
- D 作为外层 C0 的非 anchor 节点时，其 holder 必须等 D0、D1 全部声明并处理后才 seal。
- D0、D1 创建的 H 子 activation 都在 C0 的 causal lease 子树内。
- 只有两次 H 及其它相关分支全部 resolved，J 的对应 slot 才封口。

### 8.4 Lease outcome

Lease outcome 只描述 holder 的结果：

- SUCCESS
- EMPTY
- SKIPPED
- UNREACHABLE
- FAILED
- CANCELLED

它不携带业务 payload，也不直接决定 bucket 字段是否满足。字段满足由 ContributionStore 判定；closure 由 lease 判定。

静态图可以有环，但实际 lease ID 每次按因果创建关系唯一，运行时 lease graph 必须保持无环。有限循环最终 resolved；无限 echo 正确行为是持续活动，只有显式 finish、超时或 cancel 能终止。

## 9. 显式前驱链和 SLB

### 9.1 下游可见前驱

每个 DataEvent 或无数据 settlement 都携带：

    order_lane_id
    delivery_id
    predecessor_delivery_id | None
    order_event_id

前驱必须是同一消费 lane 上，该下游实际可见的直接前驱：

- 第一个事件 predecessor 为空。
- 后续事件指向已声明的上一事件。
- 如果某次 producer yield 不会投递给该 lane，它不能成为该 lane 的前驱。
- 同 yield 的 group、slot、branch 和 Broadcast facet 是并列投递，不能互指。
- 网络发送调用顺序不能产生业务前驱。

DataEvent 提交成功后，本地账本记录 CONTRIBUTION_COMMITTED。没有 payload 的事件使用 DeliverySettlement 落定：

- SKIPPED
- UNREACHABLE
- FAILED
- CANCELLED

后继先到时放入 pending inbox。前驱达到当前阶段所需 milestone 后，按链释放后继。

### 9.2 分层消费

所有可见事件都携带前驱，但不同节点只消费需要的层级：

- 普通 PREFIX_JOIN：等待 predecessor 的 CONTRIBUTION_COMMITTED，用于恢复同 slot 的逐帧业务顺序。
- 非 SLB DIRECT：记录前驱但不等待 activation 完成。
- SessionLoadBalance 节点：等待 predecessor order event 的 ACTIVATION_SETTLED。
- ABC：不使用逐帧 predecessor gate，在 threshold 满足时统一按 TokenPath 偏序排序。

### 9.3 Order event

order event 的粒度由静态计划确定：

- direct：输入可见事件。
- prefix join：anchor root occurrence。
- ABC：无 order event。

同一 order event 可能同时命中 SLB 节点多个 group。这些 group 互为并列，可以按实现资源策略并行或任意先后执行，但不能建立假前驱。只有所有 group 都进入 DONE、SKIPPED 或 IMPOSSIBLE 后，OrderBarrier 才发出 ActivationSettlement。

这样可保证：

- H 只维护同一 C occurrence 内 D0、D1 的顺序。
- J 只维护外层 C0、C1 的顺序。
- 内层 D token 在 J 上游 join 后已折叠，不会泄露成 J 的额外排序维度。
- C1 可以提前 ready，但必须等 C0 的 order event 落定后执行。
- C0 一旦 ready 就可执行，不需要等待 C1 完成。

FAILED 或 CANCELLED 仍会落定前驱，防止等待链死锁；GC fence 会阻止被释放的后继继续执行业务。

### 9.4 实现约束

- NodeRuntime 的 queue/reducer task 归 `(CompiledGraph engine, owner loop, node)`
  所有，并在 Engine 生命周期内由多个请求共享；GraphCallContext 只保留请求级
  binding、activity、取消和资源所有权。HandlerRegistry 仍为该请求的本地静态
  target 注册轻量 handler，但 reducer 状态只在该请求实际收到 Data、Settlement
  或 Lease 时产生。同图请求可以经过不同业务节点，未产生 payload 的分支仍可能
  通过 Settlement/Lease 完成因果闭合，禁止把静态节点集合解释为请求实际执行路径。
- PredecessorLedger、ContributionStore、LeaseRegistry、Bucket 和 Activation 状态由每个 NodeRuntime 的单线程 reducer 串行修改。
- 共享 NodeRuntime 的 fence、discard 和 tombstone 回收必须严格限定 RequestKey；
  禁止用全 Runtime 的 settle/clear 处理单请求取消。
- 跨 event loop 只通过 thread-safe inbox 和 owner_loop.call_soon_threadsafe 唤醒。
- 禁止跨 loop 共享 asyncio.Event 或 asyncio.Lock。
- 禁止固定 sleep 轮询。
- predecessor 未声明且对应 scope 已关闭时，判定协议错误，不能永久等待。

## 10. 通信信号

新协议使用有明确边界的 sealed union：

| 信号 | 唯一职责 | 禁止承担的职责 |
|---|---|---|
| DataEvent | 业务 payload、完整 path、group/slot、前驱和 lease 引用 | 不表示 slot 完成 |
| DeliverySettlement | 无 payload 的可见事件落定 | 不携带业务数据，不封口 contribution |
| ActivationSettlement | SLB order event 的 activation barrier 落定 | 不作为普通 DataEvent |
| LeaseSeal | 声明 holder 不再产生 child | 不表示业务字段已满足 |
| LeaseSealBatch | 合并传输多个有序 LeaseSeal | 不合并 lease 身份，不并行 reducer action |
| ResultEnvelope | wait、business finish、error 和成功封口 | 不参与 token path 或业务 group |
| ERROR | 失败或取消的最终结果；亦可作为远端首错候选 | 不产生 PathToken |
| SYSTEM_FINISH | 成功或空完成的最终结果 | 失败、取消时禁止发送 |

Transport 使用普通 RPC 成功返回表示消息及其资源已接管，不再定义 DeliveryAck/AckStatus 返回结构。成功 wire 返回为空对象，发送接口返回 None；异常表示交付失败。这个返回不提供持久化保证，也不能当作 contribution 或 activation 完成。

DATA 在资源复制或引用接管、接收处理完成后返回。RPC 超时不会取消实际接收任务，物理 reader 仍由原生 owner 持有，直到真实完成或通过 fence 确认排空。

- DATA 默认等待 3 秒，目标 Role 的 `data_delivery.timeout_s` 配置默认值，`interfaces` 下按目标接口覆盖。必须为有限正数，拒绝布尔值；旧失败重试次数配置不再接受。本地和远端使用相同策略。
- 仅容量 Busy 按通用 backpressure 策略等待，可取消；超时、通信错误、协议错误和业务失败不重放消息。
- participant retirement 在接收端等待原生完成通知，不占下一代 ingress 准入；最终 drain 仍等待所有物理 owner。
- 超时或取消不能证明远端已停止读取。目的端 fence 必须确认 reader 退出；无法确认时隔离资源。安全丢弃的 DATA 在 discarded WORK 结算后才能成功返回。
- Owner 在发送前登记目的端；远端参与者首次向新目的端发送前通过 WORK 向 Owner 登记。同一目的端的并发首次发送共享登记，返回 Owner 自有 graph_call 节点无需登记。
- DATA 使用异步 IPC/TCP RPC；超时或取消后丢弃连接，避免迟到响应污染后续请求。
- SETTLEMENT、LEASE、RESULT、WORK 保持各自完成条件和 `send_timeout`，同样只重试 Busy。取消 fence 必须等待读取退出及必要清理。

例如目标 Role 配置：

```yaml
decoder:
  data_delivery:
    timeout_s: 3.0
    interfaces:
      decode:
        timeout_s: 5.0
```

发往 decoder.decode 的 DATA 等待 5 秒，其他接口等待 3 秒。完整图角色集合须共同升级，不提供旧 ACK 或 replay 协议兼容层。

旧 ARRIVED、SLOT_EOS、UNREACHABLE CtrlKind 不迁移。UNREACHABLE 仅作为 DeliverySettlement 或 Lease outcome 的明确状态。

## 11. 首帧、forward 与错误

所有 forward 统一规范化为 async iterator：

    ordinal = 0
    async for payload in forward_result:
        create event and token
        route and send immediately
        ordinal += 1
    seal activation lease

禁止：

- 预取第一帧；
- 缓存第一帧等待第二次 anext；
- 根据是否出现第二帧重新解释第一帧；
- generator 结束后才批量发送已产生帧。

行为：

- direct 下游可在上游 generator 仍阻塞时执行第一帧。
- prefix join 的第一帧立即进入 contribution，但要等 causal closure 才能 fire。
- ABC 第一帧若满足全部 threshold，可以立即 fire。
- generator 结束只 seal lease，不修改已发事件的 ID、path 或前驱。

错误策略：

- EMPTY、SKIPPED、UNREACHABLE 是局部软结果。
- 软结果可令某个 group IMPOSSIBLE，但不自动令 GC 失败。
- forward 异常、协议不变量破坏、动态 count 冲突和框架资源错误是硬 FAILED。
- 硬失败立即建立 GC fence，禁止新 activation 和 output。
- 已经发送并提交的业务帧不回滚。
- 所有未落定 predecessor 和 lease 以 FAILED 落定。
- 首个硬失败保存结构化 payload，并在分布式 owner 汇合。
- 终态前的因果/transport/runtime 清理失败时，仲裁完成后只发送一个最终
  ERROR；不得再发送 SYSTEM_FINISH。
- Role、MemoryManager、global-parameter lifecycle 等资源尾清理与基线一致，
  在最终 ERROR/SYSTEM_FINISH 发布并释放 session 调度权后执行；其失败记录日志，
  不得反向改写已经提交的公开终态。

## 12. GC 生命周期与结果流封口

ActivityLedger 事件驱动地跟踪 source、activation、入站接收 inbound 和终结 fence。入站 activity 从等待旧资源释放 epoch 开始，覆盖物理数据读取及接收收尾；终态清理必须等待这些 reader 退出。一次 activation 的持有范围覆盖 forward、动态 batching 真正返回、全部业务数据发送以及 `coordinator.complete()` 产生的尾 settlement；不得在最后一帧 payload 交付返回后提前 release。状态变化主动通知 waiter，禁止固定周期轮询。

远端不发布公开 terminal。远端 context 在入站 admission 和受管任务完成后检查本地资源静默；inbound、activity 和 reducer retained values 全部归零后才启动本 epoch 的临时资源释放。batch physical hold 可进一步延迟释放，但不会阻塞取消结果。观察期内新帧取消 retire 计时，连续静默达到 TTL 后仅回收本地 context。hard-orphan TTL（`__OMNI_FLOW_REMOTE_CONTEXT_HARD_ORPHAN_TTL_SEC__`，默认 1800 秒，0 禁用）不是全图成功证明；协议中断或不确定传输不得借 TTL 推断成功或安全复用源内存。终态资源清理仍是本地 idle fast path 的幂等兜底。

失败或取消可能恰好打断调用方正在等待的业务发送，而远端 handler 已进入 teardown 并即将回传 `SettlementEvent`/`LeaseEvent`。若 Owner 的公开终态已经冻结，这类尾部控制消息只做幂等 ACK，不再进入业务 handler，也不得改变公开结果；其作用仅是解除远端发送并使 idle-TTL 回收能够完成。普通 `DataEvent` 和业务 `ResultEnvelope` 在终态后仍严格拒绝。

GraphSettled 只有在 source 关闭、活动计数归零、结果已提交且终态前必要的
因果/transport/runtime drain 完成后才能冻结。Role、MemoryManager 和 global
parameter 的资源尾清理不参与公开终态冻结。终态冻结前允许按以下优先级晋升：

    CANCELLED > FAILED > SUCCEEDED（含 empty）

因此 fail 后到达的 cancel 覆盖 fail；cancel 后到达的 fail 不得覆盖 cancel；已经暂定成功的 empty 在冻结前遇到 cleanup/迟到硬错误仍晋升 FAILED。相同优先级的多个失败只保留首个 payload。

结果流只有两种合法封口：

- SUCCEEDED：唯一、最后的 SYSTEM_FINISH；business finish_flags 不结束 GC。
- FAILED/CANCELLED：唯一、最后的 ERROR；不发送 SYSTEM_FINISH。取消 ERROR 的 `data.cancelled` 为 true，且 `error`/reason 非空。

ERROR 之前已经提交的 wait/business finish 不回滚。任何最终 ERROR 或 SYSTEM_FINISH 之后的结果都是协议错误。

Role 兼容层把 ERROR 转为 `GraphCallResult(success=False, error=...)`，把成功 SYSTEM_FINISH 转为 `finish_flags_or={"__system_finish__": []}`。消费者必须把 ERROR 和 SYSTEM_FINISH 都视为流终止结果。

## 13. session / GC 调度

### 13.1 FIFO

同一 session 下多个 GC 保持严格 FIFO：

- 每个 engine 的 GCScheduler 维护 session 队列。
- 只有队头可进入 RUNNING；terminal 发布或 cancel drain 主动唤醒下一 GC。
- 与基线 `78b91d83133de7f12c80e80259079616d4009694` 一致，session FIFO
  在公开终态提交后立即释放；上一 GC 的 Role/MM/global-parameter 资源尾清理
  可与下一 GC 重叠，不得把小 chunk 的固定清理成本串入 prefill 关键路径。
- 不使用轮询检查队头。

cancel_pre_call 默认保持 True：

- Role 在新请求 admission 前快照本地 active controls 与 Redis active GC ID。
- 新 GC 自身不在取消集合。
- 对前序 GC 调用同一个公开取消入口并等待 drain。
- 只有 DRAINED 或已自然消失的 NOT_FOUND 可继续 admission。
- PARTIAL、异常或非空 failures 必须回滚新请求登记并阻止 admission。

cancel_pre_call=False 时只正常排队。

禁止为了可用性绕过未完成的前序取消，让两个同 session GC 并发执行。

## 14. 公开 Graph Call 与 Cancel API

保留原 graph_call_with_cancel 的位置参数和行为，只在参数尾部增加可选 gc_id。

`graph_call_with_cancel` 因回调返回 False、调用方 task 取消、超时或连接断开触发的隐式取消，按基线只取消当前进程持有的 graph handle，并调用一次 `on_cancel`。公开 `cancel_graph_call`、`cancel_session` 以及 `cancel_pre_call` 使用 Redis endpoint snapshot 做集群级 fanout，从而调用仍活跃的远端业务 cancel hook。

节点是否声明 `cancel_<interface>` 只决定框架能否主动终止已经进入业务后端的计算，不决定控制流取消门控。每个 `ActivationRequest` 在真正调度业务 forward 或结果 sink 前都必须查询该 `RequestKey` 的 Redis cancel tombstone；命中后直接 fence 本地 GC context，不得执行或继续传播该 activation。为了限制 Redis 开销，同一进程对“未取消”结果只允许使用毫秒级短缓存（默认 20ms，用于合并同一波并发 activation），对“已取消”结果使用 300s 本地正缓存。查询失败必须 fail-closed 并终结该 GC，禁止按“未取消”继续执行。首个业务 cancel hook endpoint 的登记仍与 tombstone 读取保持原子化，以封闭检查后、hook 启动前的竞态窗口。

新增：

    async def RoleImpl.start_graph_call(
        ...,
        session_id: str,
        gc_id: str | None = None,
        cancel_pre_call: bool = True,
    ) -> GraphCallHandle

    async def RoleImpl.cancel_graph_call(
        session_id: str,
        gc_id: str | None = None,
        *,
        wait: bool = False,
        cancel_id: str | None = None,
        reason: str = "user_cancel",
        timeout: float = 30.0,
    ) -> list[str]

    async def RoleImpl.cancel_session(
        session_id: str,
        *,
        wait: bool = False,
        cancel_id: str | None = None,
        reason: str = "user_cancel",
        timeout: float = 30.0,
    ) -> list[str]

GraphCallHandle：

- 立即暴露 RequestKey。
- 支持 async result iteration。
- 提供 wait() 获取终态。
- 提供 cancel()，调用 engine 的 request-local fence/drain。
- 原 graph_call_with_cancel 作为 callback wrapper 使用 handle，不再另建一套取消路径。

取消默认：

- 先写 Redis tombstone，再快照 active-interface endpoint。
- 并发通知快照中的 endpoint，并同时取消 initiator 本地 graph control。
- 默认 `wait=False`，有限等待 30 秒完成 endpoint 请求；`wait=True` 还等待本地和远端 drain。
- hook/fence ACK 后，endpoint drain 在后台继续；`wait=True` 通过第二阶段状态等待观测 drain 结果。
- endpoint、hook 或 drain 失败返回 partial 和 failures；不回滚 tombstone。

## 15. Redis 控制面

### 15.1 Key schema

取消控制面只使用兼容基线的三个前缀：

    omni:cancel_gc:{session_id}:{gc_id}
      HASH: __graph__ marker，以及 instance_id -> interface endpoint 字段

    omni:cancel_session:{session_id}
      SET: active gc_id

    omni:cancel_mark:{session_id}:{gc_id}
      STRING: cancellation tombstone

不存在 token-path 专属 session queue/meta、participant、cancel ACK 或 outbox key。

### 15.2 原子时序

graph 注册事务按顺序删除同 gc_id 旧 tombstone、写 `__graph__`、设置 TTL、加入 session active set。gc_id 重用因此从一个新 generation 开始。

interface 注册在同一 Redis 事务内写 endpoint 并读取 tombstone。这保证并发取消二选一：取消 snapshot 看见 endpoint，或迟到 interface 看见 marker 并在业务执行前自我 preempt。

取消时序固定为：

1. 从 session active set 和本地 active controls 得到目标 GC ID；
2. 为所有目标 GC ID 写 tombstone；
3. tombstone 之后只做一次 endpoint snapshot；
4. 通知 snapshot endpoint，并取消 initiator 本地 graph control；
5. `wait=True` 等待本地 graph 和已接受 endpoint drain。

graph finish 删除 endpoint hash 并从 session set 移除；tombstone 按 TTL 自然过期。Redis 不可用或 endpoint 请求失败必须进入 receipt failures/异常路径，不得伪报 DRAINED。

### 15.3 TTL 与写放大

graph hash、session active set 和 tombstone 都设置有限 TTL。Redis 写次数按 GC 和 active interface 计数，不随 frame/yield 数增长；禁止逐帧更新取消控制面。

## 16. 路由与 Round-Robin

业务数据路由使用 transport 的 request-local canonical route cache；取消 endpoint discovery 是 Role/ServiceRegistry 的独立协议，两者不得共享状态类型或把取消消息注入数据图。

要求：

- RoundRobin 的不同 GC 可以选到不同实例。
- 同一 GC 的同一 node/ordinal 不允许中途漂移。
- Broadcast 使用 ordinal 0..N-1 分别登记。
- 只有实际走到的 node 建立 route，未执行分支不污染 cache。
- lease/control 首次需要到达 sink 时也可触发 route resolution，保证无业务 DataEvent 的分支仍能正确关闭。
- cancel fanout 只使用 active interface 发布的 endpoint snapshot。

每个服务进程仍生成 boot_id 供 transport route identity 使用；Role 取消 handler 必须再次核对当前 active interface，避免 Redis stale endpoint 误调用业务 hook。

## 17. 节点本地取消

Role 保留兼容 HTTP 控制路由：

    /_cancel_graph_call_

取消不复用 DataEvent，不沿静态业务图传播，也不产生 PathToken。独立 CancelEnvelope/CancelAck wire family 已删除。

本地状态机：

    ACTIVE -> hook + process-local fence -> engine drain -> terminal ERROR

处理顺序：

1. handler 根据 `(RequestKey, interface)` 重新检查 active window；stale endpoint 不调用 hook。
2. active hook 执行后写不可逆 process-local fence，随后启动 request-local engine drain。
3. owner loop 通过 thread-safe bridge 执行实际 context cancel；禁止跨 loop 共享 asyncio primitive。
4. engine fence 禁止新 activation、bucket fire、业务 output 和 result，并取消当前 forward/anext task。
5. 未落定 activation、predecessor 和 lease 使用非空 reason 结算为 CANCELLED。
6. cleanup barrier 清理 reducer、handler、route cache、tmp cache 及原生 global parameter 资源；预加载与其子操作由同一 Data Flow request 的最终 Cleanup::Finish 确认物理排空，不建立 CF 会话订阅 refs，也不在 activation 之间提前结束 request。
7. 最终 owner 发布一个 `data.cancelled=true` 的 ERROR，不发布 SYSTEM_FINISH。

跨 loop 唤醒使用 owner_loop.call_soon_threadsafe；禁止共享跨 loop asyncio.Event 和 20ms watcher。

取消 fence 生效后，即使后继因 predecessor CANCELLED 被释放，也不能继续业务执行。pre-cancel 和 active cancel 的 terminal settlement 都必须携带非空 reason。

## 18. Interface cancel hook

接口通过命名约定声明取消能力：

    cancel_<interface_name>

新签名：

    @dataclass(frozen=True)
    class InterfaceCancelContext:
        request: RequestKey
        cancel_id: str
        reason: str
        role: str
        interface_name: str
        node_keys: tuple[str, ...]
        activation_ids: tuple[str, ...]
        dp_indices: tuple[int, ...]

    async def cancel_generate(
        self,
        ctx: InterfaceCancelContext,
    ) -> None

双参数 hook：

    def cancel_generate(self, session_id: str, gc_id: str) -> None

规则：

- Role 启动时通过签名检查建立 interface 到 hook 的绑定。
- 支持 typed 单参数 async/sync hook。
- 支持旧二参数 sync/async hook。
- sync hook 在专用 executor 执行，不能阻塞 IO loop。
- 没有 hook 时为 no-op，但框架取消仍完整执行。
- 同一 cancel_id、RequestKey、interface 最多调用一次。
- 同 interface 多 activation 聚合进一个 context。
- hook timeout、endpoint 异常或部分失败不回滚 tombstone/fence，并由公开 API 抛出 RuntimeError。
- 现有 LLM 和 diffusion 的 cancel_generate 必须加入真实集成测试。

## 19. Endpoint 接受与 drain 可观测性

endpoint handler 不能在第一次请求中等待完整 engine terminal；远端 data-handler ACK 与 owner cleanup 可能因此形成 transport cycle。现行协议使用两个阶段：

1. 第一次请求同步完成 active-window 检查、hook 和 process-local fence，启动受跟踪的后台 drain，然后返回 accepted。
2. public `wait=True` 调用先让 initiator graph drain，再以相同 cancel_id/RequestKey/interface 请求 `wait_for_drain`。
3. 第二阶段只在后台 drain 成功后返回 drained；异常或丢失状态由公开 API 抛出。

后台任务异常不得仅写日志后吞掉。每个已接受 drain 都有跨 loop 可等待的 completion，并由第二阶段读取。内部 receipt 保存 endpoint snapshot、ACK 和 failures，仅用于汇总并实现基线公开失败语义；公开 API 返回已取消 GC ID 列表。

本实现没有 durable outbox、Redis ACK 表或崩溃接管 dispatcher。HTTP/远端失败、Redis 查询或标记失败以及公共调用超时直接抛异常。控制面方法不存在时保留单进程/旧测试的本地 fallback；不得声称稍后会由 outbox 自动补偿。

## 20. 旧功能迁移清单

以下公开能力必须原样迁移：

### DSL 与编译

- Graph、Role、RoleRef。
- Placeholder。
- GlobalParameters、GlobalParametersRef。
- NoBatching、DynamicBatching、ContinueBatching。
- RoundRobin、Broadcast、Keyed、SessionLoadBalance。
- Role._interface 的 inputs、inputs_or、batching_strategy、global_parameters、load_balance、input/output name map、name_map_pairs、activate_by_count、passthrough_keys、config。
- Role._graph_call 的 inputs、inputs_or、activate_by_count、wait_outputs、wait_outputs_or、finish_flags、finish_flags_or 和 name map。
- AST 反射、自动组图、GlobalParameters.name 回填、多图 gid、RoleRef/GPRef、launch flag 和现有静态校验。

### Role / Entry facade

- RoleImpl 构造参数。
- from_env、fill_from_env。
- start、stop、is_alive、wait_lower_order_roles_ready。
- graph_call_with_cancel。
- EntryImpl HTTP、timeline、token split 辅助。
- RequestMeta 现有字段和 config_from_graph。
- GraphCallResult 现有字段与 to_dict。
- SessionLockManager、SessionJobLock、请求数量限制。

### Transport、数据和资源

- InMemory、ZMQ、IPC。
- /_omni_flow_、/_graph_call_callback_、/_role_status_ 和 timeline routes。
- TensorMeta、AllocationInfo codec。
- copy_output_to_input。
- 入站张量复制任务按完整 RequestKey 分组，重复路由复用组内任务；资源释放只移除当前请求的组。失败回调核对当前任务身份，避免旧活动期回调删除新复制记录。
- 每 endpoint 每次进入本地资源静默（inbound delivery、activity、reducer retained values 均为零）时在线程池调用一次 `release_tmp_cache`，并在接受同一请求的新 copy 前等待明确 MM ACK；同一 GC 后续重新活跃后再次静默，必须再次释放这一轮新分配的临时 buffer，终态再做一次幂等兜底。
- resource_free_fn。
- origin 回程。

### Discovery、LB 和 batching

- ServiceRegistry 和 heartbeat。
- 多副本 fresh 查询通过非事务 pipeline 批量读取元数据；空索引和单副本直接读取，保留健康过滤、boot 身份检查及过期索引清理，不增加缓存或原子快照保证。
- route_key 从 request meta/user_meta 深层取值。
- SessionLoadBalance 的 session policy。
- Broadcast。
- DynamicBatching 的 batch size、wait、拆分和资源引用调整。
- batch 结果恢复各自 RequestKey、TokenPath、predecessor 和 lease，禁止用 batch 顺序代替业务顺序。

### Global parameters 和观测

- parser 可达参数扫描。
- session + owner(gc_id) acquire、renew、release。
- 下游 MM subscriber 发现。
- lease lost 触发统一 cancel。
- global_params_final_handle。
- timeline、function tracing 和跨 role span。

明确不迁移：

- FrameMessage.ctrl_kind。
- ARRIVED、SLOT_EOS、UNREACHABLE 混合控制协议。
- diamond_roots。
- 旧 activation_id 分桶公式。
- seq_id、first_seq 和连续编号缺口推断。
- 首帧缓存。
- ActivityTracker 20ms 轮询。
- 只在本进程生效的 cancelled_gcs。

## 21. 实施阶段

### 阶段 A：契约冻结和脚手架（已完成）

- 在隔离的 staging 目录中创建完整包结构。
- 写入本 DESIGN.md。
- 定义 token-path/v1 protocol version。
- 生成公开 import/API 清单。
- 将当前控制流 765 个测试按公共行为、业务场景、旧内部断言分类。
- 记录旧循环测试卡死为 legacy baseline 缺陷。

完成条件：

- 新包可导入。
- 新旧语义类型完全隔离。
- 无新代码 import 旧 runtime core。

### 阶段 B：纯模型与编译器

- 实现 RequestKey、ID、PathToken、TokenPath、LCP。
- 实现 path partial order 和稳定拓扑排序。
- 实现 activation-port graph、SCC、dominator。
- 实现 GroupPlan、JoinScope、matcher、target slice。
- 实现 fold-aware 静态检查。

完成条件：

- 语义文档中的线性、普通、嵌套、重叠和 ABC 图均生成预期静态计划。
- 歧义 root 图静态报错。
- 所有现有生产图 parse/validate 通过。

### 阶段 C：确定性单进程内核

- 实现 NodeRuntime reducer。
- 实现活跃投递身份检查、PredecessorLedger；不保留已完成消息缓存。
- 实现 LeaseRegistry 和 ContributionStore。
- 实现 Direct、PrefixBucket、ABC。
- 实现 SLB OrderBarrier。
- 实现事件驱动 ActivityLedger。
- 实现 InMemoryTransport 故障注入。

完成条件：

- 全部 token-path golden 测试通过。
- 任意消息重排和重复不改变业务结果。
- 首帧立即发送测试通过。
- 无 polling 和 task leak。

### 阶段 D：分布式和取消

- 实现 wire codec、ZMQ/IPC handler。
- 实现 ServiceRegistry protocol capability。
- 实现 RequestKey 级批量 route snapshot，禁止业务首帧 lazy discovery。
- 复用 ServiceRegistry active-GC-ID、tombstone 和 active-interface endpoint 协议。
- 实现 Role endpoint hook/fence、两阶段 drain 状态和 engine request-local cancel。
- 接入 batching、MemoryManager、global params。
- 接入 typed 和 legacy cancel hook。

完成条件：

- RR、Broadcast、多节点 cancel 和故障矩阵通过。
- Redis 取消索引写次数与 frame 数无关。
- cancel 期间无跨 GC 误伤。

### 阶段 E：Facade 和业务迁移

- 迁移 RoleImpl、EntryImpl 和 GraphCallResult adapter。
- 新增 GraphCallHandle 和 cancel API。
- 保留所有旧 import path。
- 更新消费者以 ERROR 或 __system_finish__ 作为最终结束。
- 跑全部生产 ABC 图和 nested graph-call。

### 阶段 F：切换（已完成）

- 阻止旧版本接收新 GC。
- drain 或 cancel 所有旧在飞 GC。
- 将 staging 内容一次性替换到 control_flow。
- 保留 DESIGN.md 到最终包。
- 删除 staging 包名。
- 全角色启动并校验 protocol capability。
- 完成 smoke 后开放流量。

## 22. 测试矩阵

### 22.1 Token path 和普通 group

- A -> B -> C，验证路径 A0:B0:C0。
- generator 第一帧后阻塞，验证第一帧已经发送。
- direct 两帧分别完整命中，激活两次。
- direct 两帧各只提供一部分字段，激活零次。
- 同一帧同时命中多个 group。
- root 单帧、root 多帧。
- presink 单 activation 多帧。
- presink 跨 inner activation 多帧。
- 同一字段重复值按前驱顺序形成 list。
- 网络逆序不改变 list 顺序。
- C0、C1 分到不同 occurrence bucket。
- fire path 等于所有实际参与消息 LCP+self。
- RootLease resolved 后新 DataEvent 触发协议错误。

### 22.2 嵌套和重叠

- 外层 C、内层 D 的全单帧。
- C 多帧。
- D 多帧。
- H(D0)、H(D1) 两次 activation 合入 J 的同一 H slot。
- 同帧跨 direct 和 prefix group。
- A -> B/C -> D、C -> E、D/E -> F。
- C0、C1 均属于同一 A occurrence。
- A 多帧产生彼此隔离的 F bucket。
- join 折叠后下游只看到正确外层 occurrence。

### 22.3 SLB

- 仅 SessionLoadBalance 节点启用执行保序。
- D1 网络先到，H 仍按 D0、D1 执行。
- C1 先 ready，J 仍按 C0、C1 执行。
- C0 ready 后无需等待 C1。
- success、skip、unreachable、failure、cancel 均释放前驱。
- 同 yield 的多个 group/fanout 不互相成为前驱。
- 活跃 delivery 重复投递拒绝；Busy 未准入重试不重复激活。
- 未声明 predecessor 在 scope close 时失败。
- 非 SLB direct 可按到达并行。

### 22.4 ABC

必须逐一 parse/validate：

- omni_flow/examples/llama_moe_asr/graph.py
- omni_flow/examples/llama_moe_asr/graph_history.py
- omni_flow/examples/hunyuan_image3_pipeline/e2e/graph_auto_dit.py
- omni_flow/examples/hunyuan_image3_pipeline/e2e/graph_generate.py

每个产品族覆盖：

- 静态 threshold 0、1、N。
- 动态 threshold 0、1、N。
- 跨 group。
- 跨 root occurrence。
- 同 src 多 group。
- 相同 event/field facet 去重。
- threshold 满足立即 fire。
- 每 GC 只 fire 一次。
- 选择 first N。
- LCP 为空时输出只有 ABC token。
- 外层优先 path 排序。
- 不可比较 path 保持 arrival order。

### 22.5 Cancel

- 用户指定和自动 gc_id。
- 同 session 多 GC FIFO。
- cancel_pre_call true/false。
- cancel-before-start。
- 重复 cancel_id。
- GC cancel 不影响其它 GC。
- session cancel 覆盖当时 running 和 queued。
- G1 RR 到 A、G2 RR 到 B，取消分别通知真实实例。
- route-before-cancel、cancel-before-route。
- join/cancel 同时。
- fail 后 cancel、cancel 后 fail、empty 后迟到 fail，验证 `cancel > error > success`。
- 首帧内存 copy 前 cancel。
- fence 后迟到 DataEvent 和 output 被拒绝。
- queued batch 单成员移除。
- mixed batch 只取消一个成员。
- sync、async、legacy、无 hook。
- hook 超时和异常。
- endpoint 第一阶段接受后后台 drain 失败，`wait=True` receipt 必须返回 PARTIAL/failures。
- RPC 丢包、重复和超时。
- endpoint stale/miss 不调用已结束的业务 hook。
- cancel 时 Redis 不可用。
- framework 和 MM 资源恰好释放一次。

### 22.6 SYSTEM_FINISH 和兼容

- 无 business finish 的正常 GC。
- 有一个 business finish。
- 多个 finish OR group。
- wait 结果乱序。
- empty。
- error。
- cancel。
- success/empty 的 SYSTEM_FINISH 恰好一次且最后。
- error/cancel 最后结果为 ERROR，SYSTEM_FINISH 数量为零。
- 多个并发错误只保留首个结构化 payload；远端 exception type/message/traceback 到达 owner。
- SYSTEM_FINISH 后无业务结果。
- `GraphCallResult` 和 `RequestMeta` 只暴露 `gc_id`，不再保留 `rid` 名称。
- 旧 RoleImpl/EntryImpl import path 全部可用。
- 全部 name map、passthrough、config、global parameter 场景。
- multi-graph 和 nested graph-call。

### 22.7 循环

当前旧套件在 234 项通过后会卡在：

    runtime/test_e2e_ported.py::
    TestMultiModalLoopGraph::
    test_runs_to_idle_echo

无限 echo 不应被定义为“最终 idle”。新测试对 mutil_modal_loop.py 和 mutil_modal_loop_full.py 使用明确 N 轮后停止的 fixture，验证：

- 每轮追加新 token。
- matcher 选择最右合法 anchor。
- SLB 顺序正确。
- causal lease graph 无运行时环。
- N 轮后正常 SYSTEM_FINISH。
- 无限 fixture 只能由 timeout/cancel 结束。

所有异步测试必须带超时，并在结束后断言没有残留 task、Future、bucket、lease、predecessor 或 handler。

## 23. 性能与观测

必须记录：

- GC throughput、p50、p95、p99。
- first-frame latency。
- bucket ready 到 fire。
- predecessor wait。
- final business result 到成功 SYSTEM_FINISH，或首错到最终 ERROR。
- cancel request 到各 endpoint ACK 和资源释放。
- frames、deliveries、activations。
- open bucket、contribution、lease、predecessor queue、SLB、batch。
- token depth 和 wire bytes。
- LCP 比较次数、深度和耗时。
- ABC threshold resolve 和 sort。
- duplicate、late、conflicting event。
- Redis graph marker、session index、cancel tombstone 和 endpoint 写次数。
- per-GC 峰值内存和终态残留。
- global parameter lease failure。
- timeline span 完整率。

正确性指标必须为零：

- duplicate activation；
- 成功流 SYSTEM_FINISH 数量不等于 1；
- 失败/取消流出现 SYSTEM_FINISH，或没有最终 ERROR；
- SYSTEM_FINISH 后业务帧；
- GC terminal 后残留重型上下文；
- 跨 GC 数据或取消误伤。

无业务计算 microbenchmark 的初始验收门槛：

- p95 或吞吐相比旧版回退不超过 10%。
- CPU 和峰值内存回退不超过 15%。
- Redis route 写次数不随 yield 数量变化。
- cancel latency 不出现固定 20ms 台阶。

超出门槛时必须生成对比报告并优化，不能直接切换。

## 24. 最终验收条件

只有同时满足以下条件才允许替换旧 control_flow：

1. 所有语义文档示例都有精确 token path、bucket、LCP 和 activation golden。
2. 7 个生产 ABC 图全部通过编译和关键 e2e。
3. 所有现有业务图都能唯一推导 join anchor。
4. 首帧缓存代码完全不存在。
5. ActivityTracker 式固定轮询完全不存在。
6. 普通桶不使用 activation EOS 封口。
7. SLB 不使用 seq_id、first_seq 或连续整数猜顺序。
8. cancel 支持 session 和 GC 两级、Redis marker/endpoint 时序、可选 hook 和可观测 endpoint drain failure。
9. success/empty 以唯一 SYSTEM_FINISH 结束；failure/cancel 以唯一 ERROR 结束且零 SYSTEM_FINISH。
10. 旧公开 DSL、Role/Entry、GraphCallResult、discovery、LB、batching、MemoryManager、global parameters、timeline 和 transport 能力无回退。
11. 所有测试有超时且 GC 结束后状态、任务和资源归零。
12. 集群协议握手能拒绝新旧混跑。
13. 性能和 Redis 写放大达到本文门槛。

## 25. 已锁定的设计决策

- 正式目录为 control_flow，已完成 staging 到正式包的一次性替换。
- 最终不保留双栈。
- 同 session 多 GC 保持 FIFO。
- cancel_pre_call 默认 True。
- 所有可见事件携带显式 predecessor。
- 普通桶只用 predecessor 恢复 contribution 业务顺序。
- 只有 SessionLoadBalance 节点阻塞 ordered activation。
- ABC 不使用普通前缀分桶，不使用逐帧 predecessor。
- ABC 每 GC 只 fire 一次。
- 普通重复字段单值为 scalar，多值为有序 list。
- join root 只允许静态自动推导，歧义图拒绝。
- 不实现 worker 崩溃后的业务 exactly-once 续跑。
- session cancel 只取消 snapshot 时刻已有 GC，之后新 GC 可以创建。
- cancel 使用 ServiceRegistry active GC ID、tombstone 和 interface endpoint snapshot；没有 durable outbox。
- cancel_pre_call 的 PARTIAL、控制面失败和 failures 必须阻止新 admission。
- cancel API 有限等待 ACK，默认 10 秒。
- SYSTEM_FINISH 只在 success/empty 可见、唯一且最后；failure/cancel 使用最终 ERROR。
- 硬失败后已发业务帧不回滚，但禁止后续新业务活动。
- 当前使用单 Redis；Redis Cluster 不在本次范围。
