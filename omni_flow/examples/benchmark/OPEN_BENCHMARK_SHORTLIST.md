# Omni Flow 开源 benchmark 选型

更新时间：2026-08-21。本页是数据源选型，不表示对应 adapter、模型运行或
baseline 已完成。真正可进入 accuracy baseline 的数据仍须满足：固定 revision、
许可审核、内容 receipt/hash、至少 100 个固定 sample、确定性评分或固定 judge。

## 选型原则

1. 优先采用有论文、公开评测代码、公开数据和广泛模型结果的 benchmark。
2. 同一个 task 至少使用两个独立来源；把一个数据集切成两个子集不算两个来源。
3. 数据较小的固定 100 条进入 PR；大数据集的 100/200 条固定切片进入 nightly，
   全集进入 weekly。性能测试复用同一批真实样本，并按 token、像素、帧数、音频
   时长分桶；随机或合成输入只补压力边界。
4. 合成数据只可证明 functional、协议、异常处理和 performance，不能作为
   accuracy ground truth。唯一例外是与固定版本参考实现做逐样本 parity，此时
   ground truth 是参考输出而不是合成 prompt 本身。
5. 生成任务不能只检查文件可解码。音频至少评测 intelligibility 和 naturalness，
   voice clone 再评测 speaker similarity；图片至少评测 prompt alignment 和视觉
   质量；编辑任务同时评测 edit fidelity 和 source preservation；视频再增加 temporal
   consistency。机器判定结果仍进入人工复核清单。

## 热门 benchmark 清单

| 模态/任务 | 首选 benchmark | 第二来源 | 用途与接入结论 |
|---|---|---|---|
| 文本推理 | GSM8K | MMLU-Pro | GSM8K 保留数学可重复评分；MMLU-Pro 补 14 个领域和更难选择题。DeepSeek 各拓扑使用完全相同的 sample IDs。 |
| 长文本 | LongBench-v2 | LongWriter | 前者为 503 条长上下文选择题；后者补长文长度与质量，质量 judge 未固定前保持 planned。 |
| 图片理解 | MMMU | RealWorldQA / MMBench | 三者均已固定来源版本和内容 receipt；MMBench 的 CircularEval adapter 尚未接入，因此暂不作门禁。 |
| 视频理解 | Video-MME | OmniMMI | Video-MME 用于离线短/中/长视频；OmniMMI 补流式、多轮、主动交互，不用固定图片冒充视频。 |
| ASR | LibriSpeech test-clean | LibriSpeech test-other / FLEURS | clean 与 other 是难度分层而不是两个独立来源，因此完整门禁还应接 FLEURS；三个 ASR example 共用固定 100 条 ID。 |
| 音频理解 | AudioBench | OmniBench | AudioBench 覆盖语音、场景声和通用音频理解；OmniBench 覆盖 image+audio+text 及消融组合。 |
| TTS/voice clone | Seed-TTS Eval | 固定 LibriSpeech/FLEURS 文本包 | Seed-TTS 官方 1.18 GiB 归档（英 1,000、中文 2,000）已按 SHA-256 固定并下载，提供 WER/CER 与 speaker similarity 输入；许可仍未明确，故保持 review-required/planned。普通 TTS 可复用固定 100 句，但 naturalness evaluator 仍不可省略。 |
| 语音对话 | VoiceBench | PersonaPlex FullDuplexBench | 前者评测 spoken assistant 内容，后者覆盖 pause、backchannel、打断和流畅轮次。合成打断时序只用于协议/稳定性。 |
| 全模态理解 | OmniBench | Daily-Omni | OmniBench 是 image+audio+text 选择题；Daily-Omni 补音视频时序推理。两者都需保留单模态消融，不以一个 all-input case 代替全部组合。 |
| 文生图 | GenEval | T2I-CompBench / PartiPrompts | GenEval 直接评测对象、数量、颜色和位置；CompBench 补组合关系。官方 PartiPrompts 1,632 条已固定并下载，但仍必须配固定 evaluator。 |
| 图像编辑 | GEdit-Bench | PIE-Bench | GEdit-Bench 覆盖真实编辑指令；PIE-Bench 有 700 张图、10 类编辑和 mask。judge 必须同时看到输入图和输出图。 |
| 文/图生视频 | VBench | Cosmos HumanEval | VBench 评测 16 个质量维度；Cosmos HumanEval 补 T2V/I2V 语义问题。另保存固定 seed/reference parity，不能只靠 VLM 偏好。 |
| VLA | LIBERO | VLABench | LIBERO 的 130 个任务/4 个 suite 作为首选；VLABench 补跨类别、常识和未见材质。PR 先做 action parity，nightly 再跑 success rate。 |
| 世界模型/Cosmos | Cosmos HumanEval + 官方固定 workload | VBench / TokenBench | T2V/I2V 用 HumanEval+VBench；forward/inverse dynamics、policy generation 对齐 Cosmos 官方 workload；视频 tokenizer 用 TokenBench 的 PSNR/SSIM/rFVD。 |

## 18 个 example 的推荐覆盖

| Example | Accuracy 数据源组合 |
|---|---|
| `bagel_pipeline` | 图片理解：MMMU + RealWorldQA；文生图：GenEval + T2I-CompBench；编辑：GEdit-Bench + PIE-Bench。 |
| `cosmos3` | T2V/I2V：Cosmos HumanEval + VBench；T2I：GenEval + CompBench；reasoner：MMMU + Video-MME；dynamics/policy：官方 Cosmos 固定 workload + reference parity。 |
| `deepseek_v2_llm_only` | GSM8K + MMLU-Pro；长上下文另用 LongBench-v2 + LongWriter。non-PD、local/remote 1P1D、1P2D、2P1D 首轮共用样本并做逐条一致性。 |
| `fish_speech_s2_pro` | Seed-TTS Eval + 固定 LibriSpeech/FLEURS 100 句；voice clone 增加 speaker similarity。 |
| `hunyuan_image3_pipeline` | GenEval + T2I-CompBench；双图编辑使用 GEdit-Bench + PIE-Bench。 |
| `lance_pipeline` | 图片理解 MMMU + RealWorldQA；视频理解 Video-MME + OmniMMI；生成/编辑分别使用 GenEval/CompBench、GEdit/PIE、VBench/Cosmos HumanEval。 |
| `llama_moe_asr` | LibriSpeech clean/other + FLEURS，固定 WER normalization；性能复用相同样本的音频时长分桶。 |
| `longcat_lion` | 文本 MMLU-Pro + LongBench-v2；图片 MMMU + MMBench；音频 AudioBench + LibriSpeech；视频 Video-MME + OmniMMI；流式打断另用固定合成事件轨迹做 functional/stability。 |
| `longcat_next` | 图片 MMMU + MMBench；全模态 OmniBench + Daily-Omni；图片生成 GenEval + CompBench；语音生成 Seed-TTS Eval + 固定文本包。 |
| `minicpmo_4_5` | OmniBench + Daily-Omni；图片 MMMU + MMBench；视频 Video-MME + OmniMMI；音频 AudioBench + LibriSpeech。 |
| `openvla` | LIBERO + VLABench；服务拆分正确性另保存与单体实现的固定 observation/action parity。 |
| `personaplex` | VoiceBench + PersonaPlex FullDuplexBench；打断、静音、backchannel 时序合成只作为功能和压力测试。 |
| `qwen3_asr` | LibriSpeech clean/other + FLEURS。 |
| `qwen3_omni` | OmniBench + Daily-Omni；各 text/image/audio/video 单路和组合均独立运行；输出音频再走 Seed-TTS/固定文本及 ASR+naturalness。 |
| `qwen3_tts` | Seed-TTS Eval + 固定 LibriSpeech/FLEURS 100 句；VoiceDesign、CustomVoice、Base 各自保留 workload identity。 |
| `qwen3_vl` | 图片 RealWorldQA + MMMU/MMBench；视频 Video-MME + OmniMMI。 |
| `smolvla` | LIBERO + VLABench；同 OpenVLA 先做固定 action parity，再做仿真 success rate。 |
| `whisper_asr` | LibriSpeech clean/other + FLEURS；翻译能力另设 CoVoST 2，不能用 ASR WER 代替。 |

## 可以复用或合成的数据

- TTS：从 LibriSpeech/FLEURS 固定抽取 100 句文本，按语言、长度和标点分层；生成
  音频后用固定 ASR revision 算 WER/CER，再用固定自然度模型。voice clone 必须另带
  参考说话人音频和 speaker similarity。
- 性能：复用 accuracy 的同一批样本，固定 sample ID；另外生成边界长度、分辨率、
  帧数和并发组合。随机 workload 必须记录 seed、生成器版本和真实成本。
- 流式/打断：可以合成 WAIT/STOP/rollback 事件轨迹、静音、分片和取消时点，因为
  目标是协议与状态机；语义正确性仍由 VoiceBench、OmniMMI 等真实来源证明。
- 图片/视频生成：可以固定 prompt+seed 做 reference parity，但不能自行生成标签后
  再让同一模型证明自己正确。无参考输出时使用独立、固定 revision 的 VL judge，
  baseline/test 以 A/B 和 B/A 双顺序成对判断并进入人工清单。

## 接入顺序

1. 立即扩充已有 LibriSpeech 到不少于 100 条，并接 `test-other`；新增 MMLU-Pro、
   GenEval、PIE-Bench、OmniBench 的 pinned source 条目。
2. 为 Seed-TTS Eval 完成许可审核；接入 AudioBench、VoiceBench/FullDuplexBench。
3. 实现 Video-MME/OmniMMI adapter；大媒体只在共享数据根下载，PR 用固定小切片。
4. VLA 接 LIBERO service adapter 与成功率；VLABench/CALVIN 放 nightly/weekly。
5. Cosmos 对齐官方 fixed workload，并把 Cosmos HumanEval、VBench、TokenBench
   分别绑定到语义、生成质量和 tokenizer 指标。

外部数据只写入 `OMNI_FLOW_BENCHMARK_DATA_ROOT`。新增 source 在下载前必须先写入
`sources.yaml` 的固定 revision、许可和预期内容；下载后生成 v2 content-hashed
receipt。没有 receipt 或许可结论的数据只能是 planned，不能生成 promoted baseline。
