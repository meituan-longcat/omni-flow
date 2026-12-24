# Rust/Python 全边界迁移执行计划

执行依据：用户 2026-10-07 要求按 BOUNDARIES.md 的分界全部迁移，CF/DF 同等实现。
基线/远端：1283ef85；2026-10-08 fetch 确认无新增提交。隔离目录 unified-boundaries。
目标分支 feature/rust-performance-improvements；未满足局部收益及相关 CI 无退化前不提交。

## 完成定义

每项必须包含生产调用方替换、旧机制删除、异常/取消/关闭契约测试和覆盖记录。
新增 async API 但调用方仍使用旧线程池不算完成。底层 socket readiness 不等于 operation
完成通知。纯 Rust 调用不创建 Python 对象；Python 业务代码、tensor adapter 和用户 override
才进入共享桥接。保留项必须说明具体原因和位置，不以“兼容”笼统掩盖未迁移。

状态 VERIFIED 表示对应迁移已实施并完成相关验收；已有失败及未实测范围见 VALIDATION.md，不表示所有 CI 全绿。

## 实施顺序与逐项账本

| ID | 状态 | 共享或领域位置 | 工作 / 验收 |
|---|---|---|---|
| S1 | VERIFIED | utils/native_runtime/io | 原生 socket readiness、数据/控制容量、回执后复用；最终证据及限制见 VALIDATION.md |
| S2 | VERIFIED | utils/native_runtime/completion_port、future | 有界完成槽、通知合并、有限 drain 预算；最终证据及限制见 VALIDATION.md |
| S3 | VERIFIED | shared future + DF call_json_async | owned 操作与 observer 取消分离；最终证据及限制见 VALIDATION.md |
| S4 | VERIFIED | shared business/dispatcher | role.interface、资源 callbacks 统一 owner-loop/pinned-worker；最终证据及限制见 VALIDATION.md |
| S5 | VERIFIED | shared observer/release | Context/取消/物理 drain、fork、锁外引用释放和解释器 atexit 契约已覆盖；最终证据及限制见 VALIDATION.md |
| C1 | VERIFIED | CF graph context | 结果发送、原生 ACK 与完成端口已替换；最终证据及限制见 VALIDATION.md |
| C2 | VERIFIED | CF cancellation/admission | 默认原生取消/probe，Redis登记/查询/路由/affinity均async；最终证据及限制见 VALIDATION.md |
| C3 | VERIFIED | CF resources + DF SDK | 默认 cancel/quarantine 连接同一 native owner，用户 hook 走 shared dispatcher；最终证据及限制见 VALIDATION.md |
| C4 | VERIFIED | CF transport | 默认 NativeTransport Rust 直连；最终证据及限制见 VALIDATION.md |
| C5 | VERIFIED | CF role.interface | sync/async/两类 generator 统一业务桥，保留用户函数/线程/Context；最终证据及限制见 VALIDATION.md |
| C6 | VERIFIED | CF remote lifecycle | async finalizer/retirement/bootstrap/context initializer完成，显式同步SDK保留调用线程hook契约；最终证据及限制见 VALIDATION.md |
| C7 | VERIFIED | CF output stream | emitter ACK、最后帧、取消、drain 共用 S2/S3；最终证据及限制见 VALIDATION.md |
| D1 | VERIFIED | DF MM SDK | 请求路径 native async 入口和高层调用方已连接；最终证据及限制见 VALIDATION.md |
| D2 | VERIFIED | DF MM operation service/SDK | 原子订阅+状态快照、完成事件驱动及断连对账已实施；最终证据及限制见 VALIDATION.md |
| D3 | VERIFIED | DF prefix prepare | 生产已删除 Python KV executor，MM native async + 真实 policy business；最终证据及限制见 VALIDATION.md |
| D4 | VERIFIED | DF sequence writer | 发布队列、provider/SequenceIO 索引、TTL 与回执原生化；最终证据及限制见 VALIDATION.md |
| D5 | VERIFIED | DF forward handoff | packet create/close、stream consume native async；最终证据及限制见 VALIDATION.md |
| D6 | VERIFIED | DF resources | history/KV/tmp/external outputs/media/close 同步异步共享状态机；最终证据及限制见 VALIDATION.md |
| L1 | VERIFIED | CF/DF lifecycle | 请求/媒体排空、MM stop_async、外部 loop 收尾已连接；最终证据及限制见 VALIDATION.md |
| L2 | VERIFIED | CF/DF native Drop | fork、锁外最后引用、真实 DLPack/view/fence 与同步 rollback 已复核；最终证据及限制见 VALIDATION.md |
| V1 | VERIFIED | audit script + REVIEW.md | 最新源码扫描、逐族调用方和保留理由已整理；最终证据及限制见 VALIDATION.md |
| V2 | VERIFIED | contract/integration CI | 阶段性 CF/DF/shared tests 已登记；最终证据及限制见 VALIDATION.md |
| V3 | VERIFIED | model CI / performance | DeepSeek 非双机 PD、Qwen3 Omni；最终证据及限制见 VALIDATION.md |
| V4 | RELEASE | publish | 安装清单及提交前门禁已验证；发布凭据为包含此计划的提交和远端分支，push 后执行 ff-only 同步 |


## 最终交付

最终快照 stage77 的源码、契约、模型与安装验证完成，两个 DeepSeek suite、五个 Qwen suite 同基线对照无新增门禁失败；不修改原阈值。C32 gate/tokenizer 的三轮局部收益可复现。运行时边界及保留理由见 REVIEW.md，正负性能结果、原 CI 失败和发布限制统一见 VALIDATION.md。

历史计划、首次失败及 stage71–76 中间候选保存在 MIGRATION_HISTORY.md。V4 的发布结果由 Git 提交、远端分支及 artifacts 中的发布回执登记，不重新修改已验证运行时代码。
