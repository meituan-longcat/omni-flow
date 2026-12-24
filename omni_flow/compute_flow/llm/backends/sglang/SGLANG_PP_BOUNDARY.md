# PP 推理、RPC 与 history/KV 边界

## 最新范围与启动契约（2026-10-30）

最新 GPU 证据：S13/r3 源码 + N13 release 的单机单 MM、PP2×TP1 same-slots
探针 exit0，冷/热输出一致、取消恢复、三次物理终态排空通过。普通 PP 使用 SGLang
原 batch，已删除本地额外 batch 副本；只校验原请求身份、顺序及位置，不支持重排恢复。
完整发布凭据由原 delegate 创建一次，经原 PP 消息传递，各 stage 仅附着本地完成通道。
这是 dummy 权重功能验收，不能代替真实 checkpoint 精度或 PP×TP/CP/DP 全组合验收。
下文“待运行”“每 stage 发布”的调查记录仅说明当时状态。当前正式模型 CI r14 已 exit0：
Qwen 取消稳定性，以及 DeepSeek GSM8K、MMLU-Pro、512 请求 non-PD 负载均通过。
PP2 默认 slot 与 TP2 开启 CUDA Graph 配置的相邻 GPU 探针也均 exit0；
它们仍是 dummy 权重功能检查，不是完整分布式精度矩阵。

用户明确：MM 在准入时预留足量资源，本轮不支持任何 retract/resume；单机多 MM
与跨机器 KV 合并为后续专题。下文将 retraction 或多 MM 列为单 MM PP 交付前置条件
的记录已被此范围更新取代。

单机单 MM 范围内，调度、请求转发、batch 顺序、DP 路由及 abort 传播均以 SGLang
为唯一管理方。MM 保留原生资源授权、发布及物理 IO fence，不另建 PP 调度或请求通路。
当前 stage RPC 准备/终态适配仍需审查收敛，不是最终架构要求；优先复用原请求 relay
和 PP proxy/output 消息，不能为简化代码省略真实完成证明。

当前单节点外部资源 PP 实现绑定版本化原生 `async_rpc_adapter`，先完成全 stage 准备，
结束时检查全 stage/TP 的实际完成与发布回执。Omni Flow 在共享启动边界提供默认绑定。
不再仅因 `pp_size > 1` 一律拒绝；多节点、独立 DP 和 SGLang 原生 PD loop 的未支持
组合仍由 adapter 的拓扑检查拒绝。开启优先级调度时必须禁用 priority preemption，
不能把重排队当作 MM 资源回收。普通容量和授权检查、异常排空保持有效。

当前资源边界：MM 只保留原生 allocation/producer 的授权、提交、发布回执与真实 IO
排空；请求与 batch 的唯一调度方仍为 SGLang。PP0 原 abort 负责传播，不再逐 stage
新增 abort。普通 forward 不创建第二份调度 batch，不为 retract/resume 建恢复协议。
准备与终态 stage RPC 目前仍是资源适配接线，尚不能宣称已完全合并进原请求生命周期；
后续收敛必须保留取消、部分准备失败及全部 GPU 写入完成的证明，不能增加另一套 MM
请求队列、batch 状态或完成权威。多机和单机多 MM 不在当前验收范围内。

## 前序接线记录（2026-10-30，门禁与范围以上文为准）

单机 stage-local 异步 management RPC 已接入显式 `async_rpc_adapter` 启动绑定：
每 stage 独立入口、原 stage TP agreement、原 native ReplySet 收齐回执，不再 WORLD
轮询。默认关闭；实际 callback 必须声明 async stage-local 契约。通用 collective RPC
与外部 RequestCache/Omni KV PP 的原门禁继续保留。真实 Host socket/Gloo 已验证，
在途 PP GPU 与模型验收尚未执行，不能据此宣称外部 MM PP 已支持。

完整协议、代码边界与后续准入/输出/终态接线见
[未关闭事项](../../../../../.agents/plans/delivery.md)。
当前工作树已在原 PP proxy/output ring 接入逐 forward 描述符快照和完整 stage
roster 校验；空贡献与零 token chunk 保留，Host 回归通过。Engine 已接入 stage 准备后
再 enqueue、scheduler 一次领取原 projection、全 stage/TP 最新终态汇总及清理后释放；
流式普通输出不等终态，结束帧才 join 全 stage 回执。上述新路径已有真实 MM daemon、
原生 stage socket 和双 stage 准备/排空测试（CPU 映射，非模型 forward），尚缺 PP 模型验收；retraction 数值行映射和延期
slot 释放也未完成，因此外部 KV PP 门禁继续保留。
attention-DP 准备/终态/释放已按 generate 的显式 DP 路由筛选实际资源 rank；
其他副本只返回空贡献。全 launch TP 回包仍完整验证，选中副本中的 CP 成员不会遗漏。
该路由已有四进程原生 RPC 和真实 MM 准备/失败回滚证据，尚不是 PP+DP 模型 GPU 验收。
拓扑读取复用 SGLang resolving_view，旧 DP attention 参数写法不能改变资源副本选择或绕过门禁。
下文旧版本的 opaque metadata 描述不构成当前实现或 GPU 验收证明。

## 历史边界（2026-10-28）

本轮要求完成 SGLang 与 Omni Flow 的分布式功能。下文“暂停 PP”及“本轮不实现”
仅是历史范围，不能用来排除当前工作。外部 MM PP 的启动检查仍保留：两卡 PP2
探针在此拒绝，尚未进入 GPU forward，不能记为验证通过。

取消指令复用 SGLang：入口发送一次 abort，PP0 经原请求通道逐级转发，各 stage
执行原 `abort_request`。Omni Flow 不逐 stage 再发一遍，也不维护另一套 PP 取消状态。
正常框架取消先通过原 request/allocation owner 发出 native cancel，唤醒 MM 等待，
再发送 engine abort；Python observer 被取消不等于物理资源已排空。

仍需完成的是外部资源与调度边界：

- 准入：各 stage 的异步资源准备可能先后完成，必须让所有 stage 处理相同请求批次；
  不能在每轮 scheduler 上阻塞等待全 replica，输出环可能需要前一 stage 推进下一轮。
- 发布：复用原 native producer、分配成员与 completion fence；提交不等发布，
  generate 收尾统一检查全部 stage 的真实发布回执，空成员也不能遗漏。
- 排空：复用原 request owner，等待实际 GPU、拷贝、子请求和业务清理结束；
  PP0 收到 abort 或最终 token 都不是全 replica 的物理完成证明。
- RPC：管理 RPC 与在途生成的协议仍未完成，继续保留独立门禁。

已补 request_stage_group（TP×CP）与 request_replica_group（PP×TP×CP），隔离
attention-DP 的不同请求。这只是组成员边界，四进程 Gloo 通过不代表 PP GPU
协议已完成。单卡及 TP2 dummy checkpoint 的冷/热命中、abort/恢复、终态排空
已取得局部证据，完整模型、跨机、精度与性能仍以实际 CI 结果为准。

当前任务与证据见[功能补全计划](../../../../../.agents/plans/delivery.md)。

## 历史状态（2026-10-18）

- 普通 fused PP 已先转发原始请求，再执行本地 dispatch。自管 KV 的完整
  DeepSeek PP1/PP2 IDs、logprob、hidden state 对照通过。
- 管理 RPC 生产 gate 仍关闭，包括普通 fused PP。已完成的完整DeepSeek
  GPU实验只覆盖空闲时RPC、请求间失败恢复及原生关联并发RPC；不覆盖RPC与
  在途生成重叠。结果环需要前stage继续推进，early request relay本身不足以
  证明WORLD同步不会阻塞在途结果，故恢复限制，不将实验通过记作功能交付。
- 异步 RPC 观察器按原传输关联号收敛 WORLD 完成，空 stage 也参与；只有原
  socket owner 回复。真实三进程观察器及原回归23项通过。非RPC embedding
  控制的 prepare/compute/close 阶段尚未形成 PP 契约。
- 外部 MM 的 PP 生产启动仍被拒绝。请求 rank、逐字段 writer、原生分 stage
  grants/producer 及准备/终态一致性已有局部证据，但仍欠逐 chunk 输出完成
  证明、全 stage 发布汇合、实际 GPU overlap 与跨机验收。
- 不得将输出处理中的 TP collective 直接扩大到 WORLD：后续 stage 可能仍
  等待当前 activation，形成循环等待。输出行通知必须依赖真实写入完成。

以下保留历史调查与当时范围；发生冲突时以上述状态及当前迁移计划为准。

> 2026-10-17 范围更新：用户已明确要求完成两引擎 PP、CP、跨机及异构 P/D 全矩阵。下文 2026-10-14 的“暂停 PP”“本轮不实现”仅是历史范围，不再作为延期或排除依据。当前仍缺全 stage 外部资源准入、完成与取消协议，不能只删除启动检查。当前交付与验证清单见 [.agents/plans/delivery.md](../../../../../.agents/plans/delivery.md)（历史原稿见 `.agents/plans/history.md`）。

2026-10-18 增量实现：共享模型池声明现可携带 `pipeline={stage, stages}`，SGLang
从实际进程组验证 stage 成员并透传；stage 内 TP 宽度不乘 PP。恢复查询按声明
转换全局 manifest rank，避免其他 stage 的相同本地 rank 被选中。真实 Host
两 stage×TP2 已验证注册、padding、缺 stage 拒绝、原子准入及四 rank 恢复；
尚未完成下文全 stage 请求反馈/取消/完成协议，因此外部 PP 启动 gate 仍关闭。

2026-10-14：按用户确认，本轮仅保留普通 SGLang PP 推理；PP 管理 RPC 明确报错。
本文区分当前实现与将来接入外部资源所需的边界，不新增框架或配置开关。

## PP RPC 不是推理通道

`Engine.collective_rpc` 让全部 scheduler 执行一个管理方法，例如保存权重。
它不是 generate 请求，也不是 stage 之间传递 activation 或采样结果的通道。

当前 PP loop 的顺序是接收请求、处理请求、再转发到下一 stage。原分支基线
`317f6072c1` 的 RPC handler 在方法执行后调用 world barrier；后续桥接整理使用
world 结果协商，仍依赖同样的全体参与前提。因此 PP0 等待后续 stage，而后续 stage
等待 PP0 转发请求。这是已有调度顺序与 RPC 同步范围冲突，独立于 OmniFlow MM IO。
没有据此认定当前官方 upstream 也存在同样问题。

修复边界：Engine 发包前拒绝 `pp_size > 1` 的 collective RPC；scheduler 分发前
再次拒绝直接传输的 RPC。无 callback、无 world collective、无提前成功 ACK。
不改 PP loop、生成请求、activation/结果传输。TP-only RPC 行为保留。

## 当前推理数据路径

- PP0 接入外部请求，所有 stage 仍运行本地 scheduler、batch 和本层模型计算。
- KV 按实际层分布在各 stage；若 stage 内还使用 TP，则还有对应 TP 分片。
- 最后一个 stage 生成结果，通过现有 PP output 通道返回 PP0：token IDs，以及
  按需携带的 logprob、hidden states、已有 opaque metadata。
- PP 输出还沿 pipeline 传播，以推进各 stage 的请求、batch 和资源状态。
  PP0 不能在其他 stage 仍执行旧 batch 时独自释放其 KV。

代码入口：SGLang `scheduler_pp_mixin.py` 的 `_pp_prepare_tensor_dict`、
`_pp_send_output_to_next_stage`、`_pp_prep_batch_result`；对外 socket
位于 `scheduler.py:init_ipc_channels` 的 PP0 入口。

## history 的逻辑管理位置与物理存储位置

“PP0 统一管理 history”可以作为后续接入的逻辑策略，但不意味着所有 history
tensor 都必须物理驻留 PP0 GPU，也不意味着每个 stage 都持有 history 写权限。

当前 OmniFlow 路径（尚不支持 PP 外部资源）是：scheduler 向预声明的输出 buffer
写入结果，输出回调描述已完成的行；Engine 外部的 SglangBackend 消费输出，
通过 `_KVBookkeeper._publish` 调用 `sequence_io.publish(PublishRequest(...))`，
提交 history 更新及对应 KV proof。Rust/global_param 保持资源生命周期权威。
不能把“scheduler 输出回传”当成“history 已发布完成”。

未来最小职责分配：

| 职责 | 位置/约束 |
| --- | --- |
| 请求接入、结果汇聚 | PP0 入口；PP0 内仍可能有多个 TP rank |
| history schema、序列游标和一次写入发起 | 原 backend/native sequence owner 统一维护，避免每 stage 重复声明/append |
| history 布局、容量、驻留和副本 | 使用 global_param 的现有声明与策略，不另建 PP 生命周期 |
| 模型层 KV 读写和计算 fence | 各实际 stage/TP 分片持有原生授权，按本地完成情况提交证明 |
| 最终 token/必要模型输出 | 最后 stage 经已有 output 通道返回；不回传整份 KV |
| 发布、取消及最终释放 | 原生 owner 汇总所有必要 stage 的真实完成，统一校验发布回执 |

若 history 字段包含最终层隐藏状态，必须明确传输这些实际字段；只回传 token IDs
不够。另一方面，普通文本 history 也不应无条件回传整份 logits/hidden states。
采样出的新 token 与已经计算出的 KV 有不同前沿，不能把一次采样完成当成该 token
的 KV 已在所有 stage 写完。

## 当前尚未覆盖的 PP 外部资源环节

1. `SharedKVAndWeightManager.configure_model_layout/seal_model_pools` 的参与者和
   coverage 以 TP 为范围；history reader、输出 buffer 参与者也按 TP 数量准备。
   必须描述实际 stage/TP/层覆盖，不能简单将 pp_size 乘进 tp_size。
2. 请求准备、取消和 terminal drain 目前只做 TP agreement，没有跨 stage 完成协议。
   不能仅删除 `pp_size=1` 的启动检查。
3. 已有 PP output envelope 不是任意 RequestCache 输出 schema 的完整承诺。
   需验证实际 history 字段、写入方、授权及物理 copy fence，并避免各 stage 重复写入。
4. PP0 收到 token 不足以证明全部 KV 分片已经发布；流式输出可继续采用异步提交，
   generate 结束必须统一校验所有 stage 的发布回执，取消也必须等真实物理排空。

本轮不实现上述扩展。外部 RequestCache/Omni KV 仍在启动时拒绝 PP；普通 SGLang
自管 KV 的 PP 推理不受该限制。局部测试覆盖 PP RPC 无 IO/无执行拒绝、TP RPC、
既有 PP 输出适配和桥接关闭契约；未执行多 GPU PP 模型推理或完整模型 CI。

## 本轮提交的局部验证记录

本轮以 `32f5db8c` 为最新远端基线。桥接/runtime 相关测试在迁移后复跑；
Control Flow ABI 更新需要重新构建匹配的原生扩展，旧扩展失败不计作代码回归。
匹配扩展后，取消生命周期模块为 16 passed、15 subtests passed、7 failed；
在未带本轮修改的 `32f5db8c` 独立 checkout 上复现完全相同的 7 个失败，
不能宣称该模块全绿。相关日志保存在开发环境 `/tmp/sglang-bridge-validation/`。
PP 模型实测单独进行，不能用这些局部测试替代。

### 2026-10-28: reuse the native participant RPC owner

The shared `NativeZmqRpc` already owns participant-set completion
(`omni_flow/utils/native_runtime/src/bindings/adapters/zmq_rpc.rs`, `ReplySet`).
`NativeRpcSocket.request_group_async` preserves the original owned Future and
returns only after every declared physical reply; duplicate, unknown and legacy
reply framing cannot satisfy a missing participant. Its routed mode also owns
fan-out and peer readiness. Do not add a Python reply collector or another
request lifecycle registry for PP.

Historical wiring at 2026-10-28 was single-ingress/single-reply; the explicit
stage-local path added on 2026-10-30 supersedes these transport limitations:

- `Engine._init_rpc_socket` creates a DEALER socket.
- `SchedulerIpcChannels.create` supplies `recv_from_rpc` only to rank zero.
- Later PP stages receive the original request through the pipeline relay.
- `dispatch_rpc` checks binding agreement on WORLD; `AsyncSchedulerRpc.poll`
  also uses a WORLD completion exchange for PP. Either can block the active
  microbatch/output ring despite early request relay.

Integration must establish actual stage recipient identities and transport
endpoints, with stage-local callback agreement and one native aggregate Future.
A stage-scoped command must not also be replayed through the ordinary PP relay.
Callback collective scope must be explicitly declared from its actual binding;
callbacks requiring cross-stage collectives cannot silently run under a local
agreement. A local IPC endpoint alone is not a multi-host transport contract.
The frontend must collect every stage's physical reply, including application
errors, before releasing shared resources. Unknown transport outcomes retain
ownership through the existing native failure contract.

This removes the need for a per-iteration WORLD RPC completion barrier, but does
not by itself solve generation admission order, per-stage output publication or
external KV preparation. Their gates remain in place until the corresponding
transport and resource boundaries are integrated and tested with active batches.
Current shared native RPC participant/lifecycle tests: 16 passed using the
`functional-native-stage-family-20261028` artifact. These tests exercise the
native protocol, not an enabled SGLang PP deployment.

### Routed codec interoperability (2026-10-28)

The existing correlated SGLang reply codec already matches the native ROUTER
transport: a DEALER emits `[correlation, payload]`, and ROUTER supplies its bound
peer identity. Do not append another participant frame on this path. Actual
ROUTER/two-DEALER tests cover delayed physical completion, application failure,
and observer cancellation (13 tests including existing codec checks passed).
This is not scheduler or multi-host qualification. No PP gate was lifted.

Non-DP PortArgs currently chooses local IPC even for multiple nodes; DP attention
already derives TCP addresses. A cross-stage endpoint must be explicitly shared
across nodes before connecting PP leaders. Receiving directly at each stage also
requires separating RPC from the existing PP request relay to avoid duplicate
dispatch. Callback collectives must have an explicit supported scope before
replacing WORLD agreement; arbitrary existing callbacks cannot be assumed local.

### 2026-10-30：终态失败在排空重试中保持

核查当前源码后，外部 RequestCache/Omni KV 的 PP 启动门禁及 legacy collective RPC
门禁继续保留；显式 stage-local management 路径见本文件顶部最新更新。`GenerationBridge` 的 replica group 与原生 RPC participant transport
底层能力已存在，但不能代替在途 PP admission/output/publication 协议的生产接线。
跨机器 KV 仍延期；普通 PP 的请求传播与 abort 仍由 SGLang 负责。

修复已启用路径的终态错误：`close_native_request` 消费已确认失败或取消的发布回执后，
若另一个物理清理步骤失败，重试过去会忘记原发布失败。现在保留已结算的失败消息与取消
结果，重试继续等待原 owner 的真实排空，排空完成后仍返回失败，不生成成功 ACK。
仅保存结果诊断，不新增资源生命周期、调度或完成权威；异常栈不被保存以避免引用 tensor。
CPU 回归覆盖发布失败/取消与 drain/close 失败的四种交叉情况；它不是 PP GPU 或模型精度验收。

本轮 CPU 验证：cleanup、request preparation、async scheduler RPC、external RPC dispatch/
transport 共 69 passed（84.33 秒），`CUDA_VISIBLE_DEVICES=''`；日志
`/tmp/sglang-terminal-retry-20261030.log`。使用当前 native debug 库
`/tmp/omni-preload-assigned-current-target-20261024/debug/libomni_flow_data_flow_v2_native.so`。
新回归直接驱动生产 cleanup 程序的异步调用及错误续体；该四例的 receipt/guard 是注入对象，
不能以此宣称已验证真实 GPU publication 或全模型 CI。

2026-10-30 stage-local RPC 最终 Host 回归：匹配冻结 release 产物，5 模块 **72 passed**
（102.97 秒），日志 `/tmp/stage-local-rpc-reviewed-release-20261030.log`。覆盖真实
PP2×TP2 Gloo/native transport、延迟/失败/外层取消/晚 ACK/graceful close；typed unknown、
callback 内部 timeout/self-cancel 与嵌套/隐藏异常不得发送 failure ACK。详见上述独立计划。

### 2026-10-30 后续：输出描述符接线（未解除门禁）

当前源码新增原 PP proxy/output ring 的逐 stage extras 快照（`integration/pp_metadata.py`）。
显式 input metadata 声明阻止 pure-chunk skip；launch 冻结 rid/CPU seq-length identity，
空 stage contribution 也计入完整 roster，延迟返回不重读最新 extras。零 token chunk 的
pending snapshots 留在原 Req，创建输出 packet 后释放，既有 frontend merge hook 保留
全部 forward 描述符；Omni 完整检查 stage/prefill 边界后只推进一次公共提交游标。
此前“当前源码完全没有 PP extras”的描述仅对应本轮接线之前。

该接线不等于 native publication 已完成。全 stage admission 原 handle 交接、terminal
裁剪后的全 stage receipt/drain、在途 retraction 重新投递和 GPU 仍待完成；当前 roster
发生变化时 fail closed。外部 KV PP gate 与 legacy collective RPC PP gate 均保留。
精确 owner/接口依赖和 Host 证据见 `.agents/plans/history.md`（原稿保存在 `f7ba20f8`）。

后续本地修复同时保留外层 terminal 最新裁剪 proof（消费 queued PP forward snapshots
之后继续处理本地字段），并为原 stage RPC 增加逐 TP callback 返回值；两者仍不构成全
stage terminal fence。最新 Host：PP 元数据与相关回归57通过；RPC结果/物理等待31通过；
terminal cleanup/cropped-proof链31通过。全 stage终态与实际GPU验收仍待完成。
