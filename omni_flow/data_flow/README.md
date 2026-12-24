# Data Flow

Data Flow 是 OmniFlow 的原生 Rust 内存管理与数据传输子系统（`omni-data-flow-v2` daemon + `omni_flow_data_flow_v2_native` PyO3 扩展），统一负责：

- **分页 KV / 稀疏状态缓存（`global_param`）**：基于 `ReplicaStore` 的多级物理池（Device HBM / Host / Local SSD File / 3FS ExternalKV）、细粒度页目录、有界物理传输调度器、跨机 RDMA/TCP 传输、多级水位异步 offload 与驱逐回收；
- **PD 交接与分层流式预加载（Layer-Wise Staged Preload）**：基于纯 `L1Block(P)` 页归属（`PageStripe`）、`StagedIncomingReservation` / `StagedSourceRegistry`、跨拓扑（TP/PP/DPA/DCP/KVP）异构重排与零拷贝直写 RDMA、对称 `PeerSession` 同步；
- **临时张量与权重共享（`tmp_param` / `weight_share`）**：按请求作用域管理的临时输出缓冲/可选 LRU 缓存，以及不可变模型权重跨进程零拷贝共享。

## 文档导航

- [ARCHITECTURE.md](ARCHITECTURE.md) — 整体分层架构、目录组织、物理池与多级传输（CUDA/Ascend NPU、`PackedFileVolume`/`io_uring`/GDS）、`ReplicaStore` + `MacroDirectory` 逻辑大页生命周期、`MetaStore` 元数据抽象与 6-Tier 在线成本校准
- [INVARIANTS.md](INVARIANTS.md) — 正确性与性能不变量手册（资源生命周期 DAG、物理异步 IO 围栏、元数据 7 转换缓存一致性、多级驱逐反馈环、配置 5 跳透传与优化合入自检清单）
- [PROTOCOLS.md](PROTOCOLS.md) — 统一请求准备/分配/发布/完成/取消协议、纯 `L1Block(P)` + `PageStripe` + `ComponentParallelDomain` 布局契约、跨机单 DP（split-DCP / PP / Head-TP）、Layer-Wise Staged Preload、`AckHandoffExported`、`PeerSession` 同步与 SGLang 集成边界
- [CONFIGURATION.md](CONFIGURATION.md) — Daemon 配置字段、`global_param/limits.rs` 运控超参数收敛表、全部环境变量与多节点/Redis 部署约束
- [OPERATIONS.md](OPERATIONS.md) — PD / 3-Tier / 混合注意力运维排障清单、超参数审计准则、4k 节点 Redis 容量账与实测性能/精度基线
- 子模块说明：[client/README.md](client/README.md) · [src/tmp_param/README.md](src/tmp_param/README.md) · [src/weight_share/README.md](src/weight_share/README.md)

## 目录结构

- `src/` — Rust daemon 与核心库（`common/`, `core/`, `memory/`, `lifecycle/`, `global_param/`, `tmp_param/`, `weight_share/`, `service/`）
- `client/` — Rust SDK（`rust/`）、PyO3 原生绑定（`native/`）与薄 Python 适配层（`manager.py`, `resources.py`, `sequence/`, `forward/`, `tmp.py`）
- `kernels/` — CUDA/NPU 批量拷贝与跨布局 strided 重排算子（`tensor_kernels.so`）
- `tests/` — Rust 单元/集成测试（`tests/*.rs`）、原生 Python SDK 测试（`tests/native_python/`）与适配器单测（`tests/python/`）
- `scripts/` — 原生构建与门禁脚本（`ci_native_sdk.sh`, `ci_native_device.sh`, `ci_native_transfer.sh`, `ci_native_kernels.sh`, `build_transfer_engine.sh`, `probe_model_disconnect.py`）

## 构建与验证

```bash
# Rust 单元与集成测试
cargo test --offline --locked -p omni-flow-data-flow-v2

# 发布构建 daemon 与 PyO3 扩展
cargo build --offline --locked --manifest-path omni_flow/data_flow/Cargo.toml --bin omni-data-flow-v2 --profile daemon-release
cargo build --offline --locked --manifest-path omni_flow/utils/native_sdk/Cargo.toml --profile release

# 原生 Python SDK 与适配器门禁
bash omni_flow/data_flow/scripts/ci_native_sdk.sh /tmp/df-sdk-gate cpu
python3 -m pytest -q omni_flow/data_flow/tests/python
```

开发规范详见仓库根目录 [AGENTS.md](../../AGENTS.md)：所有优化必须基于通用能力与协议不变量在共享层实现，禁止模型或 CI 用例特化，运行时 IO/等待一律走 Rust 原生 async 接口。
