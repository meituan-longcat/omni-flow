# 双向桥接收敛复核

对应候选：stage77，基于 1283ef85。最终版本已完成统一桥接、CF/DF 调用方迁移、tokenizer 原生完成通知、pinned worker 准入与解释器退出排空。四宿主同源构建、安装检查和配对契约回归已完成，stage71 模型集成发现异步路径遗漏同步锁并修复，stage72 再暴露缺省服务身份冲突；stage77 修复并重新验证。最终契约、模型与安装验收已完成；数字与原 CI 失败限制统一记录在 VALIDATION.md。

## 共享机制与领域边界

| 调用方向 | 共享实现 | 领域保留内容 |
|---|---|---|
| Python → Rust IO | `asyncio.call_native`、native owned Future、CompletionPort | CF 图/路由/准入状态机，DF MM 操作、发布和资源所有权 |
| Rust → Python async | NativeDispatchPort / DispatchSender、CallbackDispatcher | 实际用户 coroutine、输入输出对象与 Tensor 适配 |
| Rust → Python sync | native business session / stream | 用户普通函数和同步 generator；创建、next、close 保持同一业务线程契约 |
| 既有外部 Future | `future/external.rs`、`asyncio.submit_python` | 自定义 transport 接收的调用方 loop/context、thread-safe Future 协议 |
| 同步 SDK | `python.rs` 统一解释器进出、同一 native 状态机的同步入口 | 显式阻塞调用语义；不能从 async 框架路径借线程池调用 |
| 短元数据 | `with_native_lock` / `with_native_state`、KeyedGate.try_acquire | 无竞争不主动交出 GIL；有竞争先释放 GIL；不允许锁内 IO 或 Python callback |

还保留四类纯 Rust 物理退休 Busy 重试：`client/rust/{sequence,kv_sequence,blob,history_write}.rs` 的 allocation/producer 最后引用退休。该协议尚未暴露最后 Arc 释放的独立通知，250 µs async timer 只在 Busy 后重试幂等退休；它不占 Python/native blocking worker，也不替代 operation 完成通知。这是 Rust→Rust 协议后续可优化项，不列为必要 Python 桥接，更不能宣称已消除所有 native 重试。

桥接不持有第二套 request、lease、发布或缓存状态。Runtime IO、完成交付、业务执行各自有明确契约，不用一个 executor 包住整条调用链。

## 默认 Rust → Rust 路径

- 图结果发送、内建网络传输、取消/准入、远端 context 退役连接原生 owner；默认生产 `ZmqTransport(registry=...)` 构造 NativeTransport，不调用 PublicTransport 的 Python driver。
- 默认资源 quarantine/cancel、MM 调用及序列发布保留在原生状态机。原子订阅后读取状态，完成事件驱动，不以正常态 RPC 轮询替代通知。
- SequenceIO/provider 的 pending receipts、错误留存、handle/clip 生命周期索引移入 native owner；Python 保留 schema/业务适配。
- 入站 materialize/copy 的 singleflight 和实际资源回执归 Rust；Python tensor 或 media override 经共享 dispatcher。observer 取消不销毁尚未完成的物理 owner。

## 保留 Python / 同步入口的逐项理由

| 位置 | 保留理由与限制 |
|---|---|
| `sdk/transport_zmq.py::_boundary`、`python_public_transport.rs::Driver` | 仅自定义 Python server/route cache/codec/policy 的 SDK 协议。它接受每次调用传入的外部 loop/context，不能任意绑定成 Role 的唯一工作循环；回执已复用 root external Future adapter。同步属性/策略仍需要 GIL，不能宣称此适配器是纯 Rust。 |
| `python_public_transport.rs::OverrideSelector` | 实例、类、动态装饰及自定义属性访问均可改变真正用户 override；当前测试要求修改可观测。不能缓存一次结果后绕过用户代码。默认 NativeTransport 仍直接执行 native 实现。 |
| `python_lease_mailbox.rs` / `global_param_groups_lifecycle` | 自定义 async context manager 的 enter/exit 必须在调用者原 Task 执行，才能保留 ContextVar token、异常抑制和 body 可见性；不能改成另一个 dispatcher Task。原生 lease coordinator/mailbox 保留该 SDK 协议，完成等待复用 shared Promise/Future，默认系统资源路径仍直接 native。 |
| `client/forward/llm.py` | SGLang forward 在实际 Compute/TP 线程生成访问和 CUDA 完成事实；本地 publish_many 传原生 producer handle，跨进程 ticket/proof 是传输协议，不能将其当成本地冗余 JSON 一律删除。失败同步 wait 保留真实 fence。 |
| `client/tmp.py` 的 tensor materialization/copy 与模型/权重初始化 | 真正 torch/CUDA 操作须在业务线程执行；native IO 使用 async 伙伴。显式初始化/Compute 同步 API 保留调用线程及顺序。 |
| `resources.rs::RequestAttempt/WeightAttempt::drop` | 仅同步权重访问/加载事务中使用，外围已释放 GIL；必须先确认取消/回滚，不能后台化后假装清理完成。 |
| `tensor.rs::ViewLease`、DLPack deleter | native view/fence 控制物理释放；Python capsule/Tensor 的最后引用仍遵守解释器与实际 CUDA 生命周期，不制造成功 ACK。 |
| CF PyClass Drop（lease/profiler/aggregator/RPC server） | 统一 `with_python` / `without_gil` 释放 native owner，避免持 GIL join；Python 引用最后释放仍由 PyO3 管理。不是吞吐热路径，也不能简单删 GIL 入口或后台丢弃 owner。 |
| Compute tokenizer | 默认 `submit_wait` 复用 root Promise，队列等待和结果通知均不进入 Python；parser process 的 `process_batch` 仍直接执行。只有显式 `submit(job, external_future)` 才执行调用方 Future 的 done/set_result/callback；它是实际用户协议，回调重入 submit/close 明确拒绝。分词微批调度留在 Compute 领域，不能移入 bridge。 |
| Compute worker / Python-only infrastructure | decoder forward executor 承载实际用户 normalize/decode/publish 与 torch/CUDA；Entry HTTP body 解码、外部 SGLang loop、媒体编码器和进程 join 是 Python 业务/外部协议。它们不属于 CF/DF 的 Python→Rust IO 执行池。旧 `omni_flow/control_flow` 是独立 Python 实现，不能把它的 to_thread 计成 native SDK 残留。未对这些独立业务 executor 宣称消除或测得收益。 |
| Role backend/infrastructure stop | 在请求和物理资源 drain 后停止实际模型/解析器进程，再关 MM/HTTP；自定义业务关闭语义保留。其同步进程 join 不计作请求期 native IO 已异步化，后续关闭延迟单独测量。 |

## 本轮发现并修复的问题

1. C32 媒体释放不能用 Arc 引用数判断最后 observer；异步局部引用的析构顺序可能让空索引残留。显式 observer 登记在相同索引锁下完成，最后物理成功退出才退役空条目，失败/并发新增不删除。
2. Qwen CI 暴露 Role worker loop 与 HTTP observer loop 混淆。dispatcher 保持唯一 worker owner，结果允许另一个 loop 等待；首次绑定与 engine setup 串行化。真实双循环 C32 测试检查 callback 线程、错误身份、失败重试和跨循环关闭。
3. 发布诊断起点曾放在 drain 之后，低估耗时。同步/异步校准测试验证 drain 和 lengths 各自时间，不用错误埋点证明收益。
4. provider 退休完整 Receipt 移出锁后析构；纯元数据查询复用现有短锁辅助函数，删除重复实现。
5. tokenizer 独立扩展只启用 Python feature；`with_native_state` 必须跟随 IO feature 编译。增加 python-only/no-feature 构建验证，避免宿主 feature 合并掩盖独立包编译失败。其默认纯 native 结果不再创建 concurrent.futures.Future。
6. 解析图审计暴露 pinned worker 准入队头阻塞：公共队列先取得全部 stream permit，再把这些任务投到同一个 worker，其他 worker 无可用名额。准入移入实际 worker 的 native continuation；等待 semaphore/ACK 仍释放 worker，原流并发上限、取消及创建/next/close 线程契约保留。
7. PersonaPlex 默认 history 读取异步化后必须仍观察用户 `_history_length` 和 `_match_history_session` override；两层均复用 shared invoke_adapter_async，并加实际业务 worker 调用测试。
8. Tmp 获取/导出及 embedding 输出申请补全 async 伙伴，并迁移音频、视觉、TTS、Triton 与所有 native role example 的 async 调用方；共享适配在异常时清理借用 Tensor，保持用户 override、调用方 CUDA stream 和真实 fence。CPU/CUDA 实际 MM roundtrip 与取消 traceback 生命周期均纳入回归。
9. 解释器退出时，Future.result 已就绪不代表外部完成回调已退出 GIL。新增共享 Future worker 排空/join，通过 root callbacks 按阶段统一所有扩展的退出：先排空完成回调，再关闭业务 worker，最后停止 Future 队列；保留 native/business 重入，覆盖 CF/DF 两种导入顺序；fork 子进程不访问继承锁。实际子进程测试在旧二进制丢失完成回执，新二进制正确排空。此项不代替应用显式 request/operation drain，也不宣称能够在任意未关闭业务下安全终止解释器。
10. 删除无调用方的 InboundAdmission blocking_wait、NativeOutput::Event、ClientConnection::idle_alive；同步 remote-idle wrapper 仅供已有核心合约测试。

## 发布与验收

- root setup.py 显式映射 `utils/native_runtime` 为 `omni_flow_python_rust_bridge`；用 setuptools 实际构建该包后，在 `/tmp` 独立导入全部 7 个 Python 模块通过，原始文件逐字节匹配。
- CF、DF Python 扩展及 MM daemon 必须同源构建一起验证，不能只推 Python 层。stage71 同时构建 CF、DF、MM daemon 与 tokenizer；冻结源码/二进制哈希及测试日志保存在实验 artifacts。
- 新增运行时代码复核未发现 DeepSeek/Qwen 身份优化分支。AST 扫描所有 native 路径及 examples 的 async 方法，只剩两处 `_resource_request` 同步 MM 调用；它们只解析本地已登记的请求身份，无 IO。词法/AST 扫描不能代替传递调用契约审查。
- 已验证的局部 gate/metadata 收益与模型端到端结果分开报告。stage47 PD TPOT 回退及 Qwen callback loop 失败均保留，不能视作当前候选已通过。
- 复核范围同时包含默认 native 路径与自定义 override、同步 SDK、初始化、Drop/close。残留字面匹配必须按真实调用方解释，不能把调用次数当作耗时证据。
- 性能结果不能概括成全链路均加速：stage63 实际 prefix 完成后 loop resume 明显缩短，短请求 SequenceIO 人工对照仍较慢；详细负向数据也必须保留。

## 最终收敛检查

- 208 个变更/新增路径逐项与 stage71 冻结快照比较，运行时代码完全一致；当时只有五份验收/设计文档在更新。后续 Qwen 暴露两处遗漏同步锁，stage72 对其修复并增加 C32 CPU/CUDA 回归，重新冻结；未把旧扩展混入模型测试。
- CF SDK / DF client 无 `ThreadPoolExecutor`、`run_in_executor`、`to_thread` IO 包装。运行时词法扫描中唯一 DF 同类命中是 `scripts/probe_model_disconnect.py` 的测试负载驱动，不是 SDK 请求实现。其余匹配按上表区分实际业务、Python-only legacy、同步 SDK 与测试。
- 通用层不导入 CF/DF 模型类，不判断模型、角色、checkpoint 或 CI 身份；领域状态、张量 schema、分词微批策略仍由各自模块维护。
- 跨动态库用版本化 C 函数表、字节帧、opaque owner 和完成回调，不跨 ABI 传 Rust Arc/Vec/Future；完成前保留原 provider，不创建第二套 MM owner。
- 不能宣称所有路径更快：纯 Python MM 替身小图 complete 均值 +22.6%，probe-on 发送回执 envelope 也上升；短 SequenceIO 对照负向结果保留。模型门禁与明确局部收益分别决定是否可提交，性能未知范围不写成已优化。

- stage71 Qwen C32 及独立 C32 CUDA Tmp 回归均复现 Future worker 被同步 mapping 锁耗尽，stage72 将两个异步导出路径改为 lock_async。其他 StateMutex 家族逐项检查：请求期 lease/sequence/registry 均走 async 锁；ResourceTensor.dlpack、同步权重加载只在显式同步或真实业务线程使用阻塞锁；CF 新建 hold 的初始化锁未发布、无竞争。实际模型及 C32 回归仍是提交前硬门禁。

- Docker 安装脚本的 PATH export 只影响该 shell。镜像显式将 native bin 安装到 `/usr/local/bin` 并持久声明 `OMNI_FLOW_V2_DAEMON`，避免新 daemon 已安装但下一层/运行时找不到。该发布配置不改变 stage72 已冻结运行时代码；本轮验证 wheel 安装与脚本语法，未重建完整镜像。

- stage72 长稳发现 capability 别名不能充当跨阶段服务身份：没有 role 绑定时两个资源域错误共享 master。stage73 将缺省身份解析到 manager 的规范资源名，同步/异步入口共用 `_service_id`；显式 PP/TP 分组与 role 契约保留。它是领域资源绑定，不按模型/角色身份选择算法；Redis 退役 fence 不变。新增真实 MM/Redis C32 分阶段释放回归，要求旧版确实复现、新版通过；受影响模型重新运行。

- 最终身份复核补齐同一资源的不同阶段：NativeDataFlowManager 在启动时将已有 server.role_name 绑定到 adapter-only host_service_group，复制配置以免修改调用方字典；显式 host_service_group 仍优先。没有 server 的独立 SDK 按规范资源名缺省分组。这只是原有路由身份契约的初始化，不根据身份选择优化路径。真实 manager/Redis C32 回归分别覆盖不同资源、同资源不同 role，旧实现两个场景均在 retired fence 失败，stage77 两者通过；PP/TP 显式分组的原测试保留。

- 路由分组不能写入 native sequence 的 role 字段：role/ipc 是成对的订阅协议。startup 默认只设置 adapter-only host_service_group；DataFlowV2Sequence 消费并移除此配置，不泄漏到 native tensor schema。测试同时经过真实 manager 初始化、native sequence 构造及 C32 退役/再激活，避免只测身份字符串而遗漏 native 几何校验。


## stage77 最终结论

最终 Rust 核心 CF 252、DF 402、MM 进程 63 项通过；完整模型同基线比较无新增门禁失败。局部性能收益、端到端负向指标、音频评分下降但仍过原门槛均见 VALIDATION.md。提交前再次核对全部运行时代码与最终测试快照相同；根共享层无模型/领域依赖，不保留第二套状态权威。以上 stage71/72 扫描数量为历史记录，不能替代最终快照检查。

共享 crate 中少数既有 PyClass 的 `module` 字符串仍标注 CF 扩展路径，保留 Python 类型的公开表示；它们不执行 CF import、不依赖 CF 状态或模型代码。Python 实现导入及完成机制均来自根共享包。
