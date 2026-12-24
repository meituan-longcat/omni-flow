# 服务负载策略与 DP 上报

## 执行边界

下游 Role 声明 `_interface_loadbalance`，调用者是上游路由器。下游无需运行负载选择服务。
声明是已链接 Rust 实现的版本化名字；发现协议只传名字与元数据，不传函数对象或可执行代码。
上游进程必须链接同名实现。声明不存在时使用框架默认策略；声明存在但未链接、类型错误或各副本声明不一致时明确报错。

```rust
pub type LoadBalance = fn(&LoadBalanceMeta) -> Result<LoadBalanceDecision>;
```

函数无 `self`，只接受数据快照，不接受其他函数、Python 回调或运行时服务句柄。
Rust 扩展启动时通过 `extensions::linked_registry().register` 注册
`Implementation::LoadBalance(my_policy)`；工厂属于启动注册机制，实际策略是静态函数指针。
部署端在 Role 上声明 `RustImplementation("my.load_balance.v1")`。
Python 函数及 `staticmethod` 覆写会在 Role 初始化时被拒绝。

输入包含角色、接口、请求身份、Session、每个实例的完整报告、候选列表、样本有效期和本地派发计数。
每个实例的全部 DP 信息只打包一次；候选通过 `instance_index` 引用实例。
`selection_ordinal` 和 `requested_count` 描述多目标选择，框架每次选择后更新临时派发计数。
输出 `LoadBalanceDecision.target` 必须完整匹配候选：
`role / instance_id / boot_id / ip / port / dp_idx / ipc_path`。
仅返回 IP 不足以区分同地址的进程、DP 和重启代次。框架校验结果再提交绑定。

## 框架继续拥有状态

Session 与字段亲和已有有效绑定时直接复用，不执行用户策略。
新绑定由静态函数选择，Redis 原子操作负责跨上游竞争、TTL 和绑定计数；目标 boot 改变后旧绑定失效。
策略不保存 Session，不执行取消、资源释放、重试或物理完成等待。
Broadcast 仍使用广播语义。关闭 `scheduling.enabled` 后使用原有轮询/绑定数策略。
目前字段亲和也保留有效绑定，原百分比分数触发的自动迁移已移除。

状态采样、发现、路由及派发估计统一位于 Rust `discovery` 模块：
`load.rs` 定义报告，`policy.rs` 定义静态策略，`registry.rs` 组织采样及上游选择，
`balance.rs` 管理共享亲和状态。MM 仍是容量与资源生命周期的唯一权威。

## 报告与默认策略

`LoadReport` 包含 `sequence / sampled_at / running_requests / max_running_requests / dp`。
每个 DP 包含 `running_requests` 和保留物理池身份的 `resources`，不再合并成统一分数。
入站 DATA 使用框架路由携带的 `routed_dp_index` 绑定准入票据；同请求同 DP 去重，
扇出到不同 DP 分别计数，rollback 不增加计数，容量释放后清除。
计数表示当前 running admission epoch 中已路由到该 DP 的请求，并非 GPU kernel 并发数。
实例总请求数独立统计，不能简单累加多 DP 请求数来推导。

Diffusion 默认 `load_balance.requests.v1`：优先新鲜报告，再比较请求数与本地未反映派发数。
LLM 默认 `load_balance.requests_kv.v1`：优先新鲜报告及有可用 KV 的候选，
再比较请求数，最后比较 KV 剩余比例；多物理池取瓶颈，不相加容量。
无声明默认根据快照是否有 KV 选择上述策略。缺失/过期报告使用本地派发数和轮换兜底。
派发计数按实例、boot、DP 区分，仅更新样本到达时清零；不是全局容量预留。
实际准入与容量等待仍由下游/MM 保证。

## DP 由资源创建端声明

SGLang 在创建 KV model pools 时传 `data_parallel_rank`；TokenSpeed 迁移不包含在本次提交。
MM 将 `load_scope={kind:data_parallel,index:…}` 固化到池注册，显式共享池使用 `kind:shared`。
上报按注册的 scope 分组，GPU ordinal、TP rank、PP rank 都不能代替 DP。
多个 DP 可以使用同设备，TP 多卡也可以属于同 DP。共享池在多个 DP 视图保留相同物理身份。
未声明 scope 的历史池只在 DP=1 时可无歧义使用；多 DP 拒绝猜测。

角色 MM client 在启动配置中声明逻辑 KV 参数与 revision；原生采样异步查询已封存 model manifests，
因此 worker 创建的池不依赖控制进程先处理请求才能被发现。
这些声明仅用于依赖发现，不建立第二套池所有权、缓存或释放机制。
采样按服务启动时声明的设备可见范围过滤 manifest 组件，再按注册 scope 分组；设备编号只用于可见性过滤，不用于推断 DP。
manifest 记录 data_parallel_rank，注册时验证主池 scope，热恢复只读取匹配 DP 的容量。未声明 DP 时保留原有池身份。
池 DP 编号必须与路由 DP 编号使用同一空间；越界明确拒绝，不能自动取模。
尚未验证多节点本地 DP 重编号场景，不将其视为已支持。

## 配置迁移与验证范围

```yaml
scheduling:
  enabled: true
  report_interval_ms: 100
load_reporting:
  source: auto   # auto / requests / slots
```

`requests` 只报请求；`auto` 可在 KV 尚未注册时使用请求数据；`slots` 要求各 DP 有容量资源。
删除 `request_load_pct / load_factor / selection_margin_pct / migration_* / dp_devices`；
旧配置会报错。原始 MM 物理池可以保留自身压力指标，框架不再将其当统一调度分数。
应统一升级调用方和原生扩展，不宣称旧报告协议滚动兼容。

## Review 验证记录（2026-10-20）

路由提交使用策略输入的同一不可变候选快照，校验完整身份，避免拓扑变化后按旧下标选择新实例。
默认策略每个候选仅计算一次资源指标，请求数策略不扫描 KV。

- Control Rust core：347 passed，1 ignored；Redis discovery：28 passed。
- MM Rust library：689 passed，38 ignored（最终 manifest DP 元数据修复前）。
- Rust-only 接口、Manager、模型配置及 SGLang cache layout：79 passed；最终 DP 热恢复配置回归：9 passed。
- 最终原生 MM/Control CPU 与双 GPU 上报：3 passed，覆盖分 DP、跨 client 冷发现、设备可见范围和退役移除。
- 实际 SGLang dummy-weight 引擎冷请求、热 prefix、取消和排空测试通过。
- Native ModelPools 整套：16 passed、1 failed、1 skipped。失败为 immutable revision 测试的 retire() busy；未改动 HEAD 同整套复现相同失败。单项五次候选 5/5 通过，HEAD 2/5 通过；这是既有不稳定项，不记为全通过。

完整模型 CI 使用原始 DeepSeek `deterministic_accuracy / local_single / release`，GSM8K 128、MMLU-Pro 128、性能 512 请求，未更改阈值、工作负载或 promoted baseline。
运行 `20261020T105422Z-local-1` 总 verdict passed，精度及性能门禁通过：
GSM8K 32.03125% 与基线一致；MMLU-Pro 25.0%，基线 27.34375%，下降 2.34375 个百分点，在原门禁容差内。
性能平均 TTFT 261.30 ms、TPOT 5.79 ms、输出吞吐 1007.57 tokens/s。
这些是门禁结果，不能归因成本次抽象带来的端到端收益。
模型标识 metadata-sha256:e23f03d8e6e3ad7d379a6242fc972a75e484722e0e20f65093bec69c060443f5
仅为 config/index 元数据哈希，不是完整权重哈希。Qwen3 Omni、Diffusion 完整模型 CI 和多节点 DP 重编号未实测。

可复现局部收益：相对此轮 review 前的策略实现，32 候选、每 DP 32 资源、3000 次选择、debug 构建、四对交替 A/B，
requests_kv 每次中位耗时从 2529294 ns 降至 1333447 ns（约 47.3%）；requests 在带 KV 的合成输入上从 2541553 ns 降至 6157 ns。
选择校验和一致。此实验只衡量消除重复资源扫描，不代表真实服务或 release 性能，也不与改造前 HEAD 作端到端比较。
本机原始证据：`/tmp/review-policy-ab.json`、`/tmp/review-load-model-ci/20261020T105422Z-local-1/summary.json`，
既有失败归因：`/tmp/review-model-baseline-full.log`、`/tmp/review-retire-baseline.log`。
