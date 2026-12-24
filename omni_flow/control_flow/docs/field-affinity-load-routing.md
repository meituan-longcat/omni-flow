> 历史设计与历史验证记录。当前接口以 [服务负载策略与 DP 上报](service-load-routing.md) 为准；下文百分比分数、迁移阈值和 `dp_devices` 配置已移除，不能用于当前部署。

# 字段亲和调度与负载上报：实现及异机验证

本分支 `feature/field-affinity-load-routing` 基于远端
`feature/rust-performance-improvements` 的 `efd37a51c6ef85fca8ac27f1bc89512204c6a28e`。
它是供异机运行的验证分支；框架测试不能替代模型精度、并发和性能验收。

## 1. 路由契约

在消费接口上声明 `load_balance=KeyedLoadBalance(input_key_name="hash_id")`。
输入字段支持整数和字符串；`7` 和 `"7"` 是不同身份，bool、float、tensor 不支持。
框架不读取 tensor 内容计算路由值；业务预处理负责生成稳定的内容身份。

这里的 hash 是亲和身份，并非固定的 `hash % 实例数`：首次出现的 key 在最低有效负载附近的候选中轮询，
后续使用共享绑定；无状态字段绑定达到迁移条件时，下次派发可换目标。
绑定失效、实例重启或拓扑变化后，不保证仍选择原实例。

| 策略 | 亲和范围 | 新绑定/新请求 | 负载迁移 |
| --- | --- | --- | --- |
| Keyed，指定输入字段 | 同角色、同字段名、同类型同值，跨 interface 共享 | 最低分 + selection_margin_pct 范围内轮询 | 允许，满足全部阈值 |
| Session | 同角色、同 session id，跨 interface 共享 | 最低分 + selection_margin_pct 范围内轮询 | 不迁移活跃绑定，保护私有状态 |
| Round | 不建立亲和绑定 | 启用调度时在近似负载候选中轮询 | 每次重新选择 |

不同角色、不同字段名互相隔离。关闭负载调度时恢复原 round / 绑定数量选择行为，
字段身份契约仍然存在。全角色只有一个物理实例且 DP=1 时直接路由，跳过字段提取和绑定选择；
单进程多 DP 仍需选择。图编译校验不因当前实例数量而跳过。

图校验在合并 ABC 输入前检查：每个原始 `inputs_or` 分支（包括 activate_by_count 分支）
都必须含指定字段，按输入的 local_name 匹配；字段名必须是非空字符串。
字段还须出现在实际用于选择目标的传输输入中；不要将路由字段留到下游多生产者聚合后才生成。

已迁移 34 个图中的 48 个无状态 encoder 接口到 hash_id，补齐对应预处理输出。
有跨帧私有状态的 PersonaPlex Mimi 保留 Session 策略。内容身份辅助函数位于
`omni_flow/compute_flow/encoder/affinity.py`；业务 hash 计算在业务执行上下文进行。

## 2. 配置放在哪里

配置是角色级配置，不再只由 Entry 集中指定。下面是角色配置文件片段；保留现有启动参数。
上游的 `scheduling` 控制它如何选择下游；下游的 `load_reporting` 控制自身上报。
`scheduling.report_interval_ms` 控制所在角色自身的上报周期，也用于该角色判定缓存样本过期。

```yaml
upstream_role:
  scheduling:
    enabled: true
    report_interval_ms: 100
    request_load_pct: 1.0
    load_factor: 1.0
    migration_threshold_pct: 90.0
    selection_margin_pct: 10.0
    migration_margin_pct: 10.0
    migration_percentile: 0.9
encoder_role:
  load_reporting:
    source: requests
backend_role:
  load_reporting:
    source: slots
    dp_devices:
      "0": [0, 1]
      "1": [2, 3]
```

示例角色名是占位符，替换成实际图中的角色。DP 映射使用 MM 看到的设备 ordinal，
不是假定宿主机的全局 GPU 编号；与 CUDA_VISIBLE_DEVICES、MM pool 配置一起核对。

| 参数 | 默认 | 约束/含义 |
| --- | --- | --- |
| enabled | true | 是否启用负载选择与迁移 |
| report_interval_ms | 100 | 整数 1～60000，毫秒 |
| request_load_pct | 1.0 | 0～100，每次本地派发补偿的负载百分点 |
| load_factor | 1.0 | 0～100，上报负载的乘数 |
| selection_margin_pct | 10.0 | 0～100，新分配候选与最低分的最大差值，含边界；0 在最低分并列项中轮询 |
| migration_threshold_pct | 90.0 | 0～100，迁移绝对门槛 |
| migration_margin_pct | 10.0 | 0～100，p50 门槛和最小改善量，百分点 |
| migration_percentile | 0.9 | 0～1，默认 p90 |
| load_reporting.source | auto | auto / requests / slots |
| load_reporting.dp_devices | 空 | 字符串 DP 编号到设备 ordinal 列表 |

所有浮点配置必须有限。Role 的 `server_register_query_interval` 默认 0.1 秒，控制上游发现缓存刷新；
这是不同于样本上报周期的构造参数。需要更改时在角色构建处传入，不能假定它是上述 YAML 字段。
MM daemon 配置另有 `load_smoothing_ms`，默认 300，范围 0～60000；0 禁用平滑。

## 3. 选择、补偿与迁移

有效负载 = 上报百分比 × load_factor + 当前采样周期内本地派发数 × request_load_pct。
本地补偿按物理实例、boot identity 和 DP 计数，同角色接口共享。
读取同一序号样本不清零，收到更新样本才清零；实例重启不继承旧补偿。
这是采样间的估计，不是跨全部上游的全局容量预留，实际准入仍由下游/MM 保证。

对全部候选的有效负载计算线性插值分位数。字段绑定只有同时满足以下条件才迁移：

1. 当前负载严格超过 `max(绝对阈值, 配置分位数, p50 + margin)`；
2. 当前负载减最低候选负载严格大于 margin。

例如 `[20, 30, 100]` 的 p50=30、p90=86，默认迁移门槛=90；100 的绑定可迁往20或30（默认新分配范围包含最低分 + 10）。
`[80, 85, 90]` 的门槛为95，不迁移。只影响之后的新派发；已准备的发送、重试和物理 reader
保持原目标。一个字段路由流可能触及多个实例/DP，终止控制必须覆盖所有实际目标并等待物理完成。

曾经有效但超过 `max(10 × report_interval_ms, 1000ms)` 未更新的样本按100处理。
尚无样本的兼容节点初始按0估计，因此部署时应统一升级并确认上报已建立。
负载候选筛选不替代超时、容量背压或服务健康检查。

## 4. 容量和 DP/GPU 上报

requests 使用 `100 × running_requests / max_running_requests`，上限100；无限制时贡献0。
auto 有已绑定 MM pool 时使用 slot 压力，否则回退请求利用率。
slots 没有可用已绑定容量时报告100，避免把未就绪资源当作空闲。

history 与 KV 复用 global_param 原有资源生命周期和物理 pool。相同 pool 去重，保留逻辑资源类别；
DP 取 history、KV、所属全部 GPU 中最大压力，等价于取最小剩余百分比。
共享 CPU/history 容量约束所有 DP。DP=1 默认包含全部设备；DP>1 默认设备 ordinal 等于 DP index。
TP/PP 多 GPU 对应一个 DP 时必须显式填写 dp_devices。

MM 原生异步 pool_load 接口返回容量、可用 slot、剩余百分比、原始/平滑压力和位置/epoch。
压力上升立即生效，下降使用按时间衰减的平滑统计，减少释放瞬间反复切换。
该统计是调度提示，不改变 MM 分配、发布、释放或取消的所有权。
SGLang/diffusion 通过已有 sequence/KV 绑定暴露资源，无模型名称分支。

## 5. 上游发现与 global_param

每个上游维护下游全部实例、boot、DP、负载和 MM endpoint 的发现缓存。
首个同名声明可以使用 `GlobalParameters("history", subscribers=["prefill", "decode"])`，
后续引用在图集合装配时继承；不显式声明则由编译器推导全部消费角色。
未知角色、冲突声明和遗漏实际消费者都会被拒绝。

上游传输将完整物理候选清单放入 framework metadata 的 global_parameter_subscribers。
候选描述保留实例、boot、DP、健康信息和 MM endpoint；调度用的 `load` 报告仅保留在发现缓存中，不随资源候选逐帧发送。
**候选清单不等于真实资源订阅**：不会为全部副本预分配或保留页面。
实际订阅和释放仍由被选中的下游原生 MM request owner 执行。
现存 session-scope SDK 业务回调并未全部删除，不能将本次变更理解为全仓业务接口迁移完成。
cache-aware 调度尚未实现，本次只准备候选及资源元数据，不承诺缓存命中率。

共享实现入口：`src/discovery/{load,balance,registry}.rs`、图编译与 native transport；
MM 统计位于 `data_flow/v2/src/memory/load.rs`，通过现有原生 service ABI 连接。
Python 保持声明、参数适配与业务预处理，不新增独立的运行时负载权威。

## 6. 另一台机器运行

先准备项目已有依赖、Rust/maturin、Redis、CUDA 和模型权重。使用独立 checkout 与环境，
不要将当前机器的 debug .so 拷到不同 Python/CUDA 环境。

```bash
git clone --branch feature/field-affinity-load-routing \
  https://github.com/meituan-longcat/omni-flow.git omni-flow-affinity
cd omni-flow-affinity
git submodule update --init --recursive
git rev-parse HEAD
# 激活实际运行模型的 Python 环境，再构建全部相互依赖的原生组件。
export CARGO_TARGET_DIR="$PWD/target"
export OMNI_FLOW_NATIVE_WHEEL_DIR="$PWD/target/affinity-wheels"
export OMNI_FLOW_RUST_BUILD_MODE=release
bash docker/build_native.sh all
python -m pip install --no-deps --force-reinstall "$OMNI_FLOW_NATIVE_WHEEL_DIR"/*.whl
export OMNI_FLOW_V2_DAEMON="$CARGO_TARGET_DIR/daemon-release/omni-data-flow-v2"
source omni_flow/deploy/create_env.sh
python -m omni_flow.ci examples --preflight-only --model qwen3_omni
bash omni_flow/ci/run_ci.sh examples --model qwen3_omni --run-id affinity-qwen-validation
```

wheel 输出目录仅用于本次构建，避免混入其他版本。build_native.sh 只构建不安装。
部署到所有节点时统一 Python 包、control/data 扩展、MM daemon 和配置；重启旧进程。
先用现有模型单实例配置确认精度，再将 encoder 扩为至少两个实例检验路由。
远端运行参数、模型选择和权重路径按目标机器实际配置调整，不能用空图结果替代模型验收。

## 7. 框架复验与模型验收

下面的测试使用本地 Redis 二进制；将路径换成机器实际值。Cargo 测试与 Python 扩展构建分开执行，
避免 Python feature 链接方式影响 Rust 测试二进制。

```bash
export OMNI_FLOW_REDIS_SERVER="$(command -v redis-server)"
export REDIS_SERVER_BIN="$OMNI_FLOW_REDIS_SERVER"
cargo test --manifest-path omni_flow/control_flow_rust/core/Cargo.toml --lib
cargo test --manifest-path omni_flow/control_flow_rust/Cargo.toml --tests -- --test-threads=1
cargo test --manifest-path omni_flow/data_flow/v2/Cargo.toml --lib memory::load
cargo test --manifest-path omni_flow/data_flow/v2/Cargo.toml --test service_process pool_load
python -m pytest omni_flow/compute_flow/encoder/test_affinity.py
```

原生跨扩展测试使用明确的动态库与 daemon 路径：

```bash
cargo build --manifest-path omni_flow/control_flow_rust/Cargo.toml --features python
cargo build --manifest-path omni_flow/utils/native_sdk/Cargo.toml
cargo build --manifest-path omni_flow/data_flow/v2/Cargo.toml --bin omni-data-flow-v2
python omni_flow/data_flow/v2/tests/native_python/test_native_load.py \
  --library "$CARGO_TARGET_DIR/debug/libomni_flow_data_flow_v2_native.so" \
  --control-library "$CARGO_TARGET_DIR/debug/libomni_flow_control.so" \
  --daemon "$CARGO_TARGET_DIR/debug/omni-data-flow-v2" --cuda
```

`--cuda` 测试需要至少两张可见 GPU；不能在没有设备时将跳过当成通过。

| 异机验收场景 | 必须观察的结果 |
| --- | --- |
| 单实例单DP | 无需字段绑定选择，精度与基线相同 |
| 多实例冷/热相同内容 | 同角色同字段跨接口亲和，首次在近似负载候选中轮询 |
| int/string、不同字段、不同角色 | 身份隔离，非法类型报错 |
| 连续派发、100ms采样窗口 | 本地补偿累加，新样本清零 |
| 高负载字段绑定 | 达到全部门槛才迁移，已发请求不变更 |
| Session/Mimi 连续帧 | 状态持续，不因负载迁移 |
| DP/TP GPU容量不同 | 各DP独立上报，最紧张history/KV/GPU约束选择 |
| 取消、失败、实例重启 | 无泄漏、无旧boot补偿继承、终止覆盖触及的DP |
| 多图 global_param 引用 | 首次声明继承，实际订阅保持选中目标的生命周期 |

对比相同远端基线、模型、输入、并发和设备，记录源码 SHA、原生库版本、配置、可见 GPU、
冷/热缓存、精度和 TTFT/TPOT/吞吐；局部路由开销和端到端分别报告，不修改精度基线或门槛。
本分支的提交仅为运行交接；在受影响模型 CI 与可复现局部收益完成前，不作为已验收优化合入主线。

故障排查：持续100先看slots绑定、设备映射、报告时间和MM连接；所有节点显示0先检查无限请求容量、
旧版本未上报或auto尚未绑定pool；同内容不亲和先看业务身份是否稳定、字段类型、角色/字段命名和绑定过期。
如需回滚，统一回退源码、重建并部署所有原生组件；单独关闭 scheduling 不是完整代码回滚。

## 8. 本次同步后的验证记录（2026-10-16）

以下结果来自同步到 efd37a51 后的隔离 worktree，并重新编译原生扩展；不是沿用同步前的结果。

| 检查 | 结果 |
| --- | --- |
| control core Rust 单元测试 | 333 通过，1 项原有 ignored |
| control 全部 Rust integration targets，单测试线程 | 133 通过，1 项原有 ignored |
| discovery 独立串行及默认并行复跑 | 各22通过 |
| Python 配置、图、payload、路由、订阅与 encoder/Cosmos 契约 | 106通过 |
| MM 平滑统计单元测试 | 2通过 |
| MM daemon pool_load 真实进程测试 | 1通过 |
| control/data 跨扩展原生上报 | 2通过，包含两张实际 GPU 的独立 DP 容量 |
| diff whitespace 检查 | 通过 |
| 模型端到端精度、并发与性能 CI | 未运行，留待目标机器验收 |

Python 用例范围：control 的 test_python_discovery_values、graph_define_values、graph_recording、
payload、route_resolver、transport_values、role_numeric_config、role_forward_scheduling、subscribers，
以及 encoder/test_affinity.py 和 cosmos3/tests/test_graph_contracts.py。

复查时修正了完整候选 roster 扩大旧 reachable_global_param_groups 查询结果的问题：
完整候选清单保留在 compiled plan，调用可达消费者保持原语义；增加对应边界断言，历史元数据测试保持不变。
一次并行 Redis 测试出现空发现结果，原因未确认；随后隔离串行、默认并行及完整串行套件均通过。
该现象不作为已定位或修复的问题，目标机器若复现应保留 Redis、时间戳、进程和线程负载日志继续归因。
首次 Python 收集因新 worktree 未初始化 SGLang 子模块失败，初始化固定版本后复跑通过。
构建仍有既有 unused/dead-code 和增量缓存 hard-link 警告；Python 有 SWIG 弃用警告。

### 近似负载轮询与顺序约束

新请求在 `score <= min(score) + selection_margin_pct` 的候选内轮询。
RoundRobin 复用本地游标；Keyed/Session 在原分配 Redis 事务内使用角色/亲和命名空间共享游标，
已有绑定不推进游标。批量 RoundRobin 派发逐次增加本批负载估计后再选择下一个目的端。
新分配范围与已有绑定迁移阈值相互独立，关闭调度保留旧选择规则。

输入字段可能随同一会话的帧变化，副本无法等待另一副本上的会话前驱。
因此输入亲和与 `keep_sequential_order=true` 的组合在图校验时拒绝；有序状态使用 Session，
可独立执行的内容使用无序输入亲和。直接 discovery 调用也不主动迁移明确声明有序的绑定。
