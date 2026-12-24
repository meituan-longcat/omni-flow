# Diffusion V2 状态、边界审计与待办汇总

> 整合自早期分阶段评审与迁移记录（`MIGRATION_STATUS`、`CODE_MIGRATION_REVIEW`、`IMPLEMENTATION_REVIEW`、`ALIGNMENT_REVIEW`、`SHARED_LAYER_AUDIT`、`IMPLEMENTATION_PLAN`）。

## 1. 当前模型接入状态

| 模型 | 接入形态 | Prefix / CFG 语义 | 当前状态 |
| --- | --- | --- | --- |
| HunyuanImage-3 | `DiffusionV2RoleBase` (resident SGLang) | cond GP prefix；classical/distilled CFG | 已切 V2、真实图像验证 |
| BAGEL | `DiffusionV2RoleBase` (resident SGLang) | cond GP；text/image uncond request-local | 已切 V2、真实图像验证 |
| Lance | `DiffusionV2RoleBase` (resident SGLang) | cond GP；1/2/3 路动态 CFG | 已切 V2、真实图像验证 |
| Cosmos3 | `DiffusionV2RoleBase` (resident SGLang) | positive UND 读 LLM prefix；negative UND cold-miss prefill 后发布 GP、step 内/跨请求复用；UniPC | 已切 V2、视频/action 验证 |
| SmolVLA | `DiffusionV2RoleBase` (resident SGLang) | VLM causal prefix；单 action branch；跨请求单次 physical forward | 已切 V2、真实 action chunk 验证 |
| MiniMax-H3 | graph-split Roles | joint A/V semantic chunk、TP/SP native runtime、Cache-DiT/offload | 已接 V2 公共原语并完成视频/音频验证 |

## 2. 能力边界事实表

| 能力 | 公共实现 | 当前真实接入与门禁 |
| --- | --- | --- |
| 生命周期 / admission / abort / output ownership | V2 orchestrator | 5 个 resident model 已接；H3 使用 graph-split 公共原语 |
| GlobalParameter page-KV、causal prefix、KV barrier | MM + SRT RequestCache | 5 个 resident model 已接，LLM/DiT 可共享同一物理 pool |
| cold derived prefix 自动物化/发布/复用 | V2 SGLang paged-KV planner + MM | Cosmos3 negative UND 已接；BAGEL/Lance 派生 prefix 暂未开启跨请求发布；双向 prefix 禁止入共享缓存 |
| TP / SP | resident SGLang Engine / H3 native runtime | TP 已接；SP 在 H3 已接，resident external-forward 配置 `SP>1` 显式 fail-fast |
| 跨请求物理合批 | scheduler/endpoint batch ABI | SmolVLA 已单次 forward 合批；其余 4 模型 callback 仍逐请求 forward |
| Cache-DiT | `backends/torch/cache_dit_state.py` | H3 已接（含 NaN/Inf 防护与跨 rank refresh 共识）；5 个 resident 模型未插桩 |
| CUDA / NPU Graph | `compute_flow/utils/cuda_graph.py` & `utils/compile.py` | H3 与 encoder/decoder 已共用；resident path 直调 `model_runner.forward`，开启显式图需对接 external-forward ABI |
| 量化 / offload / shared-weight | `utils/modeling/` & `diffusion/runtime/offload.py` | 共享权重发布后禁止 offload/quant 改写，shared-weight + offload 显式拒绝 |

## 3. 保留的架构边界与冻结规则

- **模块所有权**：Program/compiler/interpreter（无跨请求状态）、Scheduler/admission（只做多资源装箱，不分配 KV）、Lifecycle/output（abort/cleanup 与 consumer backpressure）、ExecutionDomain/executor（并行/组件绑定）、GP KV transaction 与 Cache-DiT（持久 page ownership vs 可丢弃特征复用）五组边界保持分离。
- **SGLang 最小插件点**：
  - `srt/managers/scheduler.py`：保留通用 `register_scheduler_endpoints(scheduler)` 挂载点，SGLang 内部不包含 diffusion 业务字段。
  - `srt/model_executor/model_runner_kv_cache_mixin.py`：在 `profile_max_num_token` 时机通过注入的 RequestCache capability 执行 barrier 与 page-count 协商（SGLang 不反向 import `omni_flow`）。
- **共享层下沉**：`utils/compile.py`、`utils/compile_config.py`、`utils/cuda_graph.py`（含 `capture_device_graph`）、`utils/device.py`、`utils/tensor_outputs.py` 为 encoder/decoder/diffusion/example 共享。
- **冻结约束**：不恢复 mutable `PipelineStage`；不新增第二套 KV allocator 或 scheduler；未实现能力（`pp_size>1`、resident `SP>1`、unsupported regional compile）一律配置期 fail-fast。

## 4. 后续 P0 门禁

1. Hunyuan / BAGEL / Lance / Cosmos 跨请求 variable-layout 单次 physical forward 合批。
2. resident endpoint 实现真实 SP shard/all-to-all/gather 并补齐 TP×SP 数值/吞吐 golden 后再解除 `SP>1` 限制。
3. 5 个 resident 模型逐个接入 Cache-DiT block probe/residual lowering 与 external-forward CUDA/NPU Graph。
4. 补齐 EP/MoE 与 quantized shared-load 的真实模型精度、HBM 与性能门禁；逐步将 Python orchestrator/scheduler/lease ledger 收敛到 Rust。
