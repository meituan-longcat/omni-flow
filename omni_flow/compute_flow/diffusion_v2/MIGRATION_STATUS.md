# Diffusion SGLang Backend 迁移状态

更新：2026-08-24

| 模型 | V2 Role | prefix / CFG 差异 | 端到端状态 |
|---|---|---|---|
| HunyuanImage-3 | `HunyuanImage3DiffusionBackend` | cond GP prefix；classical/distilled CFG | 已切 V2、真实图像验证 |
| BAGEL | `BagelDiffusionBackend` | cond GP；text/image uncond request-local | 已切 V2、真实图像验证 |
| Lance | `LanceDiffusionBackend` | cond GP；1/2/3 路动态 CFG | 已切 V2、真实图像验证 |
| Cosmos3 | `Cosmos3DiffusionBackend` | positive UND 读 LLM prefix；negative UND cold-miss prefill 后发布 GP、step 内/跨请求复用；UniPC | 已切 V2、视频/action 验证；新增缓存路径待真实模型性能复测 |
| SmolVLA | `SmolVLADiffusionBackend` | VLM causal prefix；单 action branch | 已切 V2、真实 action chunk 验证 |
| MiniMax-H3 | graph-split Roles | joint A/V semantic chunk、TP/SP native runtime | 已接 V2 公共原语并完成视频/音频验证 |

五个 resident Role 不再导入 V1 diffusion backend/request cache。公共启动使用
`runtime/migration_runtime.py::build_paged_sglang_runtime`；模型 numerics、mask、position、CFG、
latent 与输出投影保留在各自 example。

仍未完成的不是“V1→V2 类替换”，而是组合性能能力：resident SP、Hunyuan/BAGEL/Lance/Cosmos
跨请求单次 physical forward、五模型 Cache-DiT、external-forward CUDA Graph，以及 EP/量化/offload
真实模型 golden。准确能力表与 SGLang patch 决策见 `CODE_MIGRATION_REVIEW.md`。
