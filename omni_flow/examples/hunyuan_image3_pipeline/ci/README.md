# HunyuanImage-3 CI

HunyuanImage-3 CI 覆盖文字理解、图文理解、文生图和图像编辑四类任务。
release 与 quick 使用完全相同的 suite 集合，quick 仅缩小请求数，是 release
的严格工作量子集。所有精度 run 在同一批正式请求上同步采集性能；功能测试
使用独立 smoke suite，不写入精度或性能 baseline。

## 测试矩阵

| 任务 | Benchmark / workload | 正式请求数 | 并发 | `task` | steps | 精度 | 性能 |
| --- | --- | ---: | ---: | --- | ---: | --- | --- |
| 文字理解 | GSM8K | release 128 / quick 8 | release 8 / quick 8 | `understand` | - | 规则评分 | 是 |
| 图文理解 | RealWorldQA | release 128 / quick 8 | release 8 / quick 8 | `understand` | - | 规则评分 | 是 |
| 文生图 | T2I-CompBench | release 12 / quick 6 | release 8 / quick 6 | `generate` | 50 | 全部图片 vision judge | 是 |
| 图像编辑 | GEdit-Bench + IDEA-Bench（混合 1/2/3 图） | release 12 / quick 6 | release 8 / quick 6 | `auto_split` | 50 | 全部图片 vision judge | 是 |

理解类每个 run 发送 2 个预热请求；文生图和图像编辑各发送 1 个预热请求。
预热请求不计入表中的正式请求数和性能统计。release 四个正式 benchmark
合计 280 个被测请求；quick 合计 28 个被测请求。

## 固定采样

所有 benchmark 都固定数据 revision，并采用确定性选样。数据内容或预期分布
发生变化时直接失败，不能静默换题或重复题目补足请求数。

GEdit-Bench 官方数据只有单输入图。为了真实覆盖 HunyuanImage-3 的多参考图
编辑链路，不能给 GEdit 样本随意拼接无关图片，因此使用 IDEA-Bench 中具有
明确多图语义且只生成一张结果图的样本补充多图部分：

| 来源 | 图片数 | 请求数 |
| --- | ---: | ---: |
| GEdit-Bench | 1 | release 6 / quick 3 |
| IDEA-Bench | 2 | release 4 / quick 2 |
| IDEA-Bench | 3 | release 2 / quick 1 |
| 合计 | 1/2/3 | release 12 / quick 6 |

混合编辑 profile 按 sample ID 的稳定摘要固定选择和排序，并严格检查 IDEA
双图、三图源数据仍分别严格检查为 26、7 条，再按 profile 固定选择对应子集。
summary 记录样本 selection contract、
摘要以及实际的输入图片数分布。
`auto_split` 在生成图片前产生的 CoT/recaption 文本也会完整拼接，并随每条
样本同时写入 `generation-results.jsonl` 和 `generated-samples.jsonl` 的
`output_text` 字段，作为 CI artifact 保留。

T2I-CompBench 从 color、shape、texture、spatial、non-spatial、complex 和
3D spatial 七类官方 prompt 中按固定轮转顺序取样。文生图和编辑精度/性能
共用 1024×1024、50 diffusion steps 和固定 sample seed 的正式请求批次。
该模型只提供 512/768/1024 三种 size token；实测降到 768 会导致复杂局部
编辑回归，因此 release 和 quick 均保持与已有 baseline 一致的 1024。

生成图 resolution group 和条件图 VAE resize、
`<img_size_*>` 条件 token 与 SigLIP/ViT 分支继续使用模型官方的
1024 base。实现仍将生成尺寸组与条件图尺寸组分开，避免后续调整生成尺寸时
再次意外改变条件图编码语义。

## 已有小样本生成精度

生成类 benchmark 作为精度证据：release 评审 24 张、quick 评审
12 张 benchmark 输出。已有的小规模生成精度门禁继续保留：

| Suite / run | 内容 | 请求数 | 并发 | `task` | steps | 分辨率 | 精度方式 |
| --- | --- | ---: | ---: | --- | ---: | --- | --- |
| `multimodal_quality/text_to_image_judge` | 固定红方块文生图 prompt | 4 | 4 | `generate` | 30 | 1024×1024 | vision judge |
| `generation_edit_functional/two_image_material_edit` | 固定双图材质编辑、4 个不同 seed | 4 | 4 | `auto_split` | 30 | 1024×1024 | 独立功能测试；vision judge 至少 3/4 过线并取中位数 |
| `diffusion_v2_generation_ab/text_to_image_c4_distinct` | 4 个不同文生图 prompt | 4 | 4 | `generate` | 50 | 1024×1024 | pairwise 精度与性能共用请求批次 |
| `diffusion_v2_heterogeneous_ab/mixed_t2i_ti2i_c4` | 文生图、单图编辑、双图编辑、三图编辑各 1 个 | 4 | 4 | `generate` / `auto_split` | 50 | 1024×1024 | 与已有 4 图 baseline 做 pairwise judge |

其中两个 diffusion-v2 A/B run 使用仓库保存的四张 baseline 图片做精度检查，
并从同一批请求同步产出性能数据；每批单独运行 1 个 8-step warmup，warmup
不进入精度或性能样本。对应 functional suite 独立使用 8 steps、无 warmup、
无 performance contract，专门验证协议、图片完整性和不同输入模态路径。

`generate` 对齐 `request.sh t2i`：`bot_task=image`，直接进入生成图。
`auto_split` 对齐 `request.sh ti2i`、`ti2i_fridge` 和 `ti2i_pets`：
`bot_task=think_recaption`，使用 `en_unified` system prompt、自动尺寸对齐和
`cfg_distilled=false`，先经过 LLM recaption，再进入 DiT。

## 服务生命周期与 baseline

`benchmark_performance` 与同一模型的其他 suite 复用一次服务生命周期。
CI 在服务就绪后按全局 mixed 调度提交各 benchmark，每个 workload 仍保留独立
预热、正式请求和指标文件，但不再为 GSM8K、RealWorldQA、T2I-CompBench 和
GEdit-Bench 重复加载同一份 TP2 权重。这样 release/quick 的总耗时包含统一的
启动成本和混合压力，同时各 workload 的性能指标仍可分别回归。

精度与性能 baseline 使用当前 workload 计算出的 `{baseline_key}`，分别从
`ci/baselines/promoted/accuracy/` 和 `ci/baselines/promoted/performance/`
读取。首次干净运行使用
`missing_baseline: record` 记录候选结果，完成复核和 promotion 后才成为阻塞
式回归基线。pairwise 图片 baseline 继续独立保留；其文件哈希用于验证基准
数据完整性，不记录运行代码 SHA 或媒体文件的额外派生哈希。

当前最新 release/quick 结果均来自 dirty/candidate-only 运行，因此只以文件
路径和 SHA-256 登记在 `ci/baselines/index.json` 的 `provisional` 中，`active`
保持为空。两套数据按 profile 独立保留；只有 quick 文件确实缺失时，才允许
复制当前结果一致的 release 数据补齐 quick。替换 baseline 时必须从干净运行
执行 promotion，由更新工具原子更新 promoted 文件、baseline Git SHA 和索引
哈希，不能直接手工覆盖 active 文件。

四个 performance workload 各自保存一个 keyed baseline。GSM8K 和
RealWorldQA 的规则精度由同一个 suite 统一聚合，因此
`promoted/accuracy/` 只保存一个 keyed baseline 文件；该文件同时包含
`gsm8k_score` 和 `realworldqa_score`，两项指标都会独立执行回归判断。

## 可覆盖的请求数

| 环境变量 | 默认值 | 用途 |
| --- | ---: | --- |
| `HUNYUAN_IMAGE3_CI_UNDERSTANDING_LIMIT` | 128 | GSM8K、RealWorldQA |
| `HUNYUAN_IMAGE3_CI_GENERATION_LIMIT` | 12 | T2I-CompBench |
| `HUNYUAN_IMAGE3_CI_QUALITY_REQUESTS` | 4 | 固定文生图质量样例 |

混合编辑 workload 支持 release 12 条（6/4/2）和 quick 6 条（3/2/1）；
两种 profile 均按 sample ID 的稳定哈希选样并覆盖单图、双图和三图。
