# Compute Flow 采集覆盖

通过统一 Entry `mount_observability_http()` 挂载的 Timeline 和 `/profiler` 接口启停，不增加模型配置开关。

| 路径 | 新增边界 |
| --- | --- |
| Text / Audio / VAE / Action encoder | 动态 batch、实际 `_run_hook_batch` worker |
| Audio encoder | admission prepare、alignment worker |
| Vision encoder | 独立 prepare / forward / publish worker，动态 batch |
| Image / VAE / Action decoder | materialize、decode group、publish worker |
| Offline / Streaming Audio decoder | scheduler batch、独立 decode / publish worker |
| diffusion_v2 | prepare candidate、deferred local operation、backbone batch、rendezvous worker |
| Memory Manager | 成功 RPC 的执行区间及调用方 session/gc 关联；原生 Profiler 覆盖进程内 PyTorch 算子及 CUDA kernel |

新增阶段名称以 `compute/` 开头。时间为 CPU 单调时钟下的执行区间：CUDA 异步提交耗时不等于 GPU kernel 完成耗时，不插入 CUDA event、synchronize 或逐 kernel profiler。GPU kernel 与 CPU 算子使用独立 Profiler：Role / MM 进程统一开启 `profile_all_threads=True`，覆盖已有及后续 worker；SGLang Role 同时转发到 scheduler 子进程。Profiler 启动会关联同 session 的 Timeline，按 `duration_s` 自动停止。关闭时不安装 profiler 或模型 hook。

单请求阶段归入原 `session_id:gc_id` 的 request trace。混合请求 batch 只记录一个共享阶段，位于 `__compute_batch__` session，`_start.attrs.request_links` 保存父请求 span 关联，`shared_work=true`；从现有 request timeline 列表获取这些共享 trace，不能把整批耗时重复算给每个请求。阶段可能嵌套，也不能将父子耗时相加。细分 worker 的关联可能覆盖整个调度 batch，而不是仅计算 cache miss 的子集。

上下文退出后复原。采集 epoch 隔离排队任务和执行中任务，旧任务不写入下一轮 timeline。

## 关闭态

入队、调度和 worker 提交处先判断开关。关闭时使用原 callable、原队列、原 executor，不产生观测 UUID、时钟读取、ContextVar 复制、观测锁或新增 RPC，不改变取消/排空方式。队列条目保留一个默认空 tuple 的关联字段，开关判断仍有小量成本，不能称为绝对零开销。

## 验证

`control_flow/tests/test_compute_observability.py` 覆盖关闭态快速返回、已有 worker 的 timeline 上下文及停止恢复、异常清理、混合 batch 关联、采集 rollover、动态 encoder batch、音频 scheduler 和 diffusion rendezvous，以及 Vision 三段流水线。

`test_profiler_workers.py` 使用真实 Vision prepare/forward/publish、Audio decoder scheduler、diffusion rendezvous 和 MM RPC dispatcher，在启用采集前创建并预热工作线程。小张量工作负载分别验证 CPU 算子所属线程及 CUDA kernel 的 External id 关联，不以控制接口返回成功替代数据校验。MM 测试注入计算方法验证调度通道，不等于完整 allocator/RDMA 测试。

2026-09-16 在 PyTorch 2.9.1+cu128、H20-3e 上，这四条路径的 CPU/CUDA 共 8 项通过。`test_observability_disabled.py` 另验证关闭态不取观测上下文/时钟/锁，off→on→off 后已有工作线程无 Python profile hook、无残留 PyTorch profiler，最后一个临时 Timeline session 停止后台 aggregator。

关闭态局部微基准以 `7897504e` 为基线，12 轮交替顺序、每轮 300000 次调用：原 callable 选择中位数 21.49 ns，加入关闭态判断后 67.42 ns；MM 请求封装由 429.91 ns 降至 345.45 ns（移除了 function trace metadata）。这是局部成本证据，不能推导模型端到端延迟/吞吐无回归；没有运行各模型端到端非劣性实验。

SGLang 的 tokenizer manager 将 ProfileReq 转发给 scheduler 子进程，每个进程持有自己的 profiler。普通 Role/MM 复用 `/profiler/control` 开启进程内全线程采集；SGLang LLM Role 及 diffusion v2 / aligner 使用的 resident external-forward runtime 额外转发 backend start/stop，用户仍只需使用统一入口。后者在模型加载/卸载时登记，通过 Engine 原有 event loop 的 tokenizer 通道控制，不共用 forward 的 collective RPC socket，不在 forward 热路径增加分支。子进程转发目前验证了控制通道、loop 归属、部分失败及超时清理，尚未启动完整 SGLang 模型验证子进程 trace 产物。

原生 profiler 不自动展示纯 Python 函数、资源等待或 RDMA 内部细节，这些需要结合 Timeline 的边界区间解释。
