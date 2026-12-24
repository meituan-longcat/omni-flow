# Omni-Flow CI 设计

## 边界

`omni_flow/ci` 只维护模型无关的主流程：发现、覆盖检查、preflight、资源与
生命周期、请求执行、精度/性能评价、基础功能门禁、baseline 事务、清理和报告。

差异化内容全部由 `omni_flow/examples/<example>/ci/ci.yaml` 持有，包括模型版本、
部署、资源、数据集、命令、样本量、并发、生成参数、评价器、阈值和 baseline。
公共入口和 Python 核心不得出现模型白名单或模型专属默认参数。

example 的 CI 目录统一为 `ci.yaml`、`cases/`、`tools/`、`resources/`、
`baselines/`，可选保留 `README.md`。运行期 capture、promotion、decision、
finalization 审计写入 artifact 根目录，不提交到 example 源码目录。

## 主流程

```text
discover example manifests
  -> validate coverage and profile invariants
  -> preflight selected resources
  -> start one owned deployment
  -> accuracy request batches (release)
  -> quality evaluation + performance extraction from the same batch
  -> baseline gate and report
  -> owned-resource cleanup
```

基础 Python/shell 测试作为独立的 CPU-only `tests` 流程运行，不隐式启动模型。

## Release workload

公开 CI 入口只接受 `release`，按 example 声明的完整请求量和生成参数运行。
历史 manifest 中的 quick 预算仍做兼容性校验，但不能通过公开 CI 入口执行。

## 精度与性能

性能是 run 的测量能力，不是第三种重复的业务任务。能够在精度请求过程中输出
latency、throughput、TTFT、TPOT 或媒体生成耗时的 client，应在同一个 accuracy run
上声明 `performance:`，一次请求同时生成两类结果。

只有无法共享精度请求的真实 load/stress 场景才保留独立性能 run。functional run
负责协议、可解码性、输出非空、生命周期、并发、取消恢复和清理等基础能力，不能
被报告成精度通过，也不进入默认评测任务集合；需要时用 suite selector 单独运行。

所有 performance contract 必须有独立 warmup，且 warmup 不进入样本或 wall-time
统计。diffusion 的 warmup 可以降低 steps，但正式精度与性能测量必须继续使用同一
份 example 所声明的生成参数。

## 身份与 hash

公开任务身份使用稳定的 example/suite/run/profile/topology 语义字段。代码内容 hash、
媒体文件 hash、日期或临时机器信息不得进入任务名和 baseline key，也不得作为普通
example 参数重复维护。

仅在以下内部边界允许 digest：

- 原子 resume/checkpoint 防止串用；
- baseline prepare/commit 防止并发覆盖；
- deferred judge hand-off 防止结果与请求错配。

这些 digest 是事务实现细节，不是精度或性能维度。

## 资源与安全

- 所有进程、端口、Redis、shared memory 和 Ray 临时目录必须带本次 run ownership；
- 清理只作用于精确匹配的 owned resource，不执行全局 `ray stop` 或模糊删除；
- 远程/NPU deployment 由 example 声明，并通过显式 selector 与 inventory 运行；
- benchmark payload 和模型权重可在仓库外，运行产物只写入 run artifact 目录；
- checked-in baseline 位于所属 example 的 `ci/baselines/`。

## 入口

```bash
bash omni_flow/ci/run_ci.sh release
bash omni_flow/ci/run_ci.sh tests
bash omni_flow/ci/run_ci.sh device --backend npu --artifact-dir /absolute/new/artifact-dir --soak
```

设备门禁只选择后端、产物目录和压测时长；具体设备测试仍由 Data Flow
原生门禁拥有。CUDA/NPU 共用 `--soak` 的 3-Tier、RDMA、Layerwise 与
低容量/超时 chaos 契约，example 的模型与部署声明不进入该入口。
