# Entry Native Parse / Codec 迁移清单与性能基线汇总

> 整合自历史迁移与基线文档（`BASELINE.md`、`PARSE_OPTIMIZATION_VALIDATION.md`、`ENTRY_CODEC_MIGRATION.md`、`ENTRY_MODEL_INVENTORY.md`）。

## 1. 原生请求解析与 Codec 迁移状态

全仓模型 example 的图内 `parse_request` 已统一绑定至 `entry/graph_native` 或各 example 独立 Rust crate（通过 `native_bundle` 聚合），默认 HTTP 与 3 个实时入口（`minicpmo.realtime.v1`、`qwen3_omni.realtime.v1`、`personaplex`）均接入原生 graph-call owner；Python 仅保留启动期不可变资产导出（`RequestAssets`）与计算 worker 回调，无 per-request Python 解析进程池或静默回退。

| 类别 | Example | 图内 `request_parser.implementation` |
| --- | --- | --- |
| LLM / VL / EPD | `deepseek_v2_llm_only` / `llm_only` / `qwen3_vl` / `qwen4` / `deepseek_v41_flash` | 共享 Rust 文本 / 多模态解析（`qwen4`、`deepseek_v41_flash` 含 Cache-Aware 路由） |
| ASR | `llama_asr` / `llama_moe_asr` / `qwen3_asr` / `whisper_asr` | `llama_asr.parse_request` / `llama_moe_asr.parse_request` / `qwen3_asr.parse_request` / `whisper.parse_request` |
| TTS | `fish_speech_s2_pro` / `qwen3_tts` | `fish_speech.parse_request` / `qwen3_tts.parse_request`（共享 `entry.speech_http` / `entry.speech_request`） |
| Omni / Realtime | `longcat_next` / `minicpmo_4_5` / `personaplex` / `qwen3_omni` / `xiaomei_qwen3_omni` | 各自 example Rust `*.parse_request` + 原生实时 WebSocket/VAD owner |
| Diffusion / World / VLA | `bagel_pipeline` / `cosmos3` / `hunyuan_image3_pipeline` / `lance_pipeline` / `lingbot_world_v2_pipeline` / `minimax_h3_pipeline` / `openvla` / `smolvla` / `solar_h3_pipeline` | 各自 example Rust `*.parse_request`（含类型化张量字段、MM BlobStore 异步读取与 native IO 校验） |

## 2. 边界与依赖版本

- **依赖版本**：Rust codec 固定 `tokenizers = 0.23.2`（与随仓 SGLang manifest 对齐）；grammar 统一归并进 `sampling_params` 单通道转发。
- **共享原语**：输入 MM materialization 直接 await Rust OutputBridge；CPU 编码/模板渲染走有界 Rayon worker（默认 `threads=4, max_batch_size=32, max_wait_ms=1, template_mode=rust`）；取消与释放等待物理工作排空。
- **未宣称全量 CI 覆盖**：上述迁移状态反映源码绑定与本地单元/差分回归，不替代各模型的真实 checkpoint GPU/分布式 CI 验收。

## 3. 历史参考性能基线（2026-09-21 冻结快照）

条件：DeepSeek-V2-Lite，单机单卡 H20-3e，非 PD，热缓存固定 prompt，128 output tokens，四次独立启动交错 A/B（1344/1344 成功）：

| 客户端并发 | 旧 → 新 TTFT avg (ms) | 备注 |
| --- | ---: | --- |
| 1 | 60.39 → 59.57 | 基本持平 |
| 8 | 154.10 → 154.78 | 基本持平 |
| 32 | 314.57 → 282.37 | **平均 TTFT 降低 10.2%（约 32.2 ms）**，吞吐 +2.2%，TPOT +3.2% |
| 64 (R32) | 4410.46 → 4407.60 | 准入排队主导，基本持平 |

复测入口沿用 `omni_flow/examples/deepseek_v2_llm_only/benchmark_client.py`；仅确认该快照下 C32 平均 TTFT 收益，不代表全并发或尾延迟无回退。
