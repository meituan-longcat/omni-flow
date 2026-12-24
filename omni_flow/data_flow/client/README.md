# 统一 Data Flow client

统一使用 V2 Rust MM：`OMNI_FLOW_DATA_FLOW_VERSION=v2`。`manager_class()` 返回 `NativeDataFlowManager`；worker 通过 `OMNI_FLOW_V2_CLIENT_CONFIG_JSON` 接收 socket/model/revision/devices 等配置。

| 入口 | 职责 |
| --- | --- |
| `manager`、`model_resources` | 客户端配置、模型池注册/seal 发现、请求与清理编排 |
| `resources`、`tmp`、`sharded_tmp` | weight/tensor grant、临时输出、分片 tmp 与原生视图 |
| `checkpoints` | 稀疏 Linear/SWA `sequence_checkpoint` 准备、读写与边界绑定 |
| `sequence`、`sequence.identity` | KV 序列 prepare/publish、content ID 与字段常量 |
| `forward`、`forward.grouped`、`forward.placement` | KV forward 权限、producer、分组布局与发布回执 |
| `forward.external`、`forward.workspace` | 跨进程输入/输出与请求级准备 workspace |
| `forward.handoff`、`forward.stream`、`forward.inputs` | LLM/Diffusion 页交接、Layer-Wise 预加载、流式输出与输入视图 |
| `protocol` | 图和计算调用的值对象、接口及有序发布协议 |
| `allocation`、`diffusion`、`media`、`deployment` | 对应框架适配与部署辅助 |
| `rust/`、`native/` | Rust 客户端 SDK（含单 RPC `kv_prepare_lease_async`）与 PyO3 原生绑定 |

Rust SDK 在 `rust/`，PyO3 在 `native/`。三层共享 daemon 资源权威，Python 只持 native handles 和框架视图。

取消 ACK 只停止新任务；真实在途 IO 和张量视图结束后才能释放。`released=false` 保留清理身份并允许重试。发布失败仍尝试独立清理并保留原始错误。

完整架构、协议与配置说明见 [README.md](../README.md)、[ARCHITECTURE.md](../ARCHITECTURE.md) 与 [PROTOCOLS.md](../PROTOCOLS.md)。
