# Diffusion V2 代码与边界审计

更新：2026-08-24

## 结论

HunyuanImage-3、BAGEL、Lance、Cosmos3、SmolVLA 的生产 Role 已继承
`DiffusionV2RoleBase`，不再继承 V1 `DiffusionSglangBackend`。MiniMax-H3 采用 graph-split
形态，复用 V2 的合同、abort、batch/cache/parallel/compile 原语，但不强制套完整 Role base。

当前边界总体合理：scheduler、admission、abort/output ownership、GlobalParameter page-KV、
shared-weight/barrier、external-forward transport 属于 compute flow；checkpoint、prompt/history
投影、CFG 公式、mask/mRoPE、latent geometry、codec/mux 属于 example。本轮没有发现 example
私有模型代码反向进入 V2 core，也没有导入 SGLang/vLLM-Omni diffusion runtime。

但“合同存在”不能写成“生产加速已启用”。当前五个 SGLang resident adapter 的真实能力与 H3
不同，详见下表。

## 当前能力事实

| 能力 | 公共实现 | 当前真实接入 |
|---|---|---|
| request lifecycle / max-total-current-token admission / abort / output ownership | V2 orchestrator | 五个 resident model 已接；H3 使用 graph-split 公共原语 |
| GlobalParameter page KV、causal prefix、load 后 barrier 与 page-count min consensus | MM + SRT RequestCache | 五个 resident model 已接，LLM/DiT 可共享同一物理 pool |
| cold derived prefix 自动物化/发布/复用 | V2 SGLang paged-KV planner + 现有 MM | Cosmos3 negative UND 已接：仅 prefill miss 后缀，step 内与跨请求命中；BAGEL/Lance 派生 prefix 尚未启用跨请求发布 |
| TP | resident SGLang Engine | 已接，实际大小以 SRT `tp_size` 为准 |
| SP | V2 合同与 H3 native runtime | H3 已接；resident external-forward 尚无物理 shard/gather，配置 `SP>1` 现在 fail-fast |
| CFG | 公共 row identity/admission；模型数学留在 example | 五模型按各自 1/2/3-row 语义已接 |
| 跨请求物理合批 | scheduler/endpoint batch ABI | SmolVLA 已一次 forward 合并兼容请求；其余四模型 callback 仍逐 request forward |
| Cache-DiT | 公共 policy + Torch lowering | H3 已接；五个 resident model 尚未插桩，spec 默认不再虚假 opt-in |
| CUDA Graph | 公共 bounded runner + H3 | H3 已接；resident path 直调 `model_runner.forward`，绕过 SRT scheduler graph，配置开启会 fail-fast |
| INT8/FP8/offload | 公共 shared-load/quant/offload 原语 + H3 profiles | resident 模型默认 BF16、不 offload；量化共享尚无五模型 golden |
| EP/MoE | SRT 基础设施与 V2 topology contract | 可以由 SRT model runner 承接，但尚无这些模型的 EP E2E/perf golden |
| semantic chunk stream | V2 chunk contract + H3 runtime | H3 已接；五个 resident adapter 当前主要是 final latent/action 输出 |

## 本轮抽取与修复

1. 新增公共 `build_paged_sglang_runtime`，合并五个 example 重复的 resident runtime 初始化、
   shared-KV 激活、load/barrier、page capacity、planner、orchestrator 绑定。example 只提供 numerics
   factory 和模型特有 batch forward。
2. generation 分配收回 `DiffusionV2RoleBase`，改为进程单调计数；删除五份 request-key map，避免
   长跑时 key 永久增长。
3. external-forward extras 改为递归 CUDA IPC tensor transport，支持 list/tuple/dict 中的 tensor，
   并在 RPC 完成前持有临时 device tensor，修复嵌套 tensor 可能直接序列化或提前释放的问题。
4. external endpoint 不再识别 `attention_block_ids/images/timesteps` 等模型字段；完整 opaque extras
   同时暴露为 `ForwardBatch.extra` 和 `request_cache_input`。每 step info 日志降为通用 debug 日志。
5. `ForwardSpec` 增加 batch、length、request-slot uniqueness、packed input/slot/embed 数量与
   req-to-token capacity 校验，避免错误 layout 写坏 page table。
6. endpoint abort 只记录 active generation，并在 batch 结束清理，避免 abort tombstone 无界增长。
7. SGLang KV mixin 不再直接 import `omni_flow`；launch metadata 解析通过注入的 RequestCache
   capability 完成，依赖方向恢复为 SGLang → interface、OmniFlow → policy implementation。
8. V1 `compute_flow/diffusion/request_cache.py` 的本轮改动已撤回；V2 不靠修改 V1 派生类兼容运行。
9. 增加公共 content-addressed causal-prefix materialization：仍由同一个 MM allocator 分配；planner 只将
   cold miss 的写槽交给模型 forward，成功后关闭 session mapping 发布为全局内容页。forward 或 publish
   失败不会伪造命中，也不会在后续 step 静默重试半完成事务。Cosmos3 的 cond/uncond 改用独立 row
   prefix table，negative UND 从“每 step prefill”收敛为“cold miss 一次”。双向 prefix 不进入该接口，
   防止错误复用只计算了前半段上下文的 KV。

## SGLang 两处修改是否必要

### `srt/managers/scheduler.py`

需要保留，但只能保留为通用插件点。`Engine.collective_rpc` 最终按名称在 Scheduler 实例分发；若
没有一次 scheduler 实例注册，resident `ModelRunner` 无法被外部 V2 scheduler 调用。当前修改只调用
动态 RequestCache 的 `register_scheduler_endpoints(scheduler)`，SGLang 内不包含 diffusion batch、
solver、CFG、abort 或模型字段。用 import-time monkey patch 替代会更脆弱，也无法做启动 capability
检查。

### `srt/model_executor/model_runner_kv_cache_mixin.py`

需要保留。共享 pool 的安全容量只能在“所有共卡权重加载完成”之后、“SRT 分配 KV pool”之前计算；
`profile_max_num_token` 正是这个生命周期点。只在 OmniFlow Role 外层计算会早于 Scheduler 子进程的
真实权重占用，可能超分配。当前路径先 barrier，再让每个物理 GP 资源的成员上报 page proposal，
取最小值并 fail-closed。直接 `omni_flow` import 已移除；SGLang 只调用 RequestCache capability。

## 过设计与保留项

V2 非测试 Python 约 2.9 万行，规模偏大。Program/compiler/interpreter、scheduler/admission、
lifecycle/output、GP transaction 四组边界有独立 ownership，不能为了减文件数合并。H3 的 graph-split
runtime 与完整 orchestrator 也服务于不同部署拓扑，不应强制统一成一个大 Role。

真正需要收敛的是：

- `migration.py` 和 `runtime/migration_*` 已成为生产 runtime，名称仍带迁移期语义；所有模型稳定后
  应改名为 model spec/runtime，删除 `MigrationWave` 这类只写 metadata 的字段。
- `build_migration_config` 当前主要用于设计/测试 profile，五个 production Role 直接读取 YAML；在
  不能成为唯一配置入口前，不再往其中增加功能开关。
- synthetic runtime 仅保留为 core 生命周期回归，不应继续发展第二套 production feature。
- 不把 `_one`、token parser、模型参数 JSON 等小函数强行上收；它们的容错和 shape 语义不同，过度
  统一会隐藏模型错误。只有 generation、runtime construction、transport、MM publication 这类
  ownership 相同的代码进入 compute flow。

## 后续 P0

1. 为 Hunyuan/BAGEL/Lance/Cosmos 实现真正的跨请求 variable-layout physical forward，不再只让
   scheduler 组 batch 后在 callback 内串行执行。
2. 为 resident endpoint 实现真实 SP shard/all-to-all/gather 后再解除 `SP>1` fail-fast，并做 TP×SP
   数值与吞吐 golden。
3. 逐模型接 Cache-DiT block probe/residual lowering；未接入前不宣称启用。
4. 把 resident CUDA Graph 接到 external-forward ABI，而不是误用 SRT generate scheduler graph。
5. 补 EP/MoE、quantized shared load/offload 的真实模型质量、HBM 与性能门禁。
