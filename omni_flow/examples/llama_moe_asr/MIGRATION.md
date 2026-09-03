# LlamaMoE-ASR 迁移文档

将 `mllm-infer-asr` (commit `72acdc529` "moe asr llama based") 中的 ASR 模型集成到
`omni-flow` 框架，并适配 NPU (Ascend 910b) 上的 sglang 后端。

## 迁移来源 / 目标

| 维度 | 来源 (mllm-infer-asr) | 目标 (omni-flow) |
|---|---|---|
| 路径 | `mllm-infer-asr/mllminfer/{src,server}/llama_moe_asr/` | `omni-flow/omni_flow/examples/llama_moe_asr/` |
| LLM 后端 | `FluentLlmBackend` (内部封装 sglang `Engine`) | `omni_flow.compute_flow.llm.SglangBackend` (直接复用 sglang `Engine`) |
| 服务框架 | Triton Server (`tritonserver_real`) + Python backend | omni-flow `control_flow_v2` (Ray actors + ZMQ + Redis 服务发现) |
| 编排 | `LlamaMoEASR` ensemble 单进程 async loop | Graph DSL (`parse_request → batched encoder → join_input → generate`) |
| 设备 | CUDA / `flashinfer` attention | NPU / `ascend` attention backend |
| 计算精度 | FP8 block quant | BF16 (910b 暂不支持 fp8 block, 需提前转码) |

## 目录结构

```
omni_flow/examples/llama_moe_asr/
├── __init__.py
├── entry.py                          # HTTP 入口 (Entry: RoleImpl)
├── graph.py                          # 控制流图
├── config_sglang.yaml                # NPU + ascend attention_backend 配置
├── resource.yaml                     # Ray actor 资源声明 (accelerator_kind: NPU)
├── start.sh                          # 启动脚本 (Ascend toolkit + sglangnpuenv)
├── request/request.sh                # 测试请求脚本
├── encoder/                          # 音频塔 (与框架解耦)
│   ├── encoder.py                    # DFSMN + LLaMA-style Transformer + VGGTF encoder
│   ├── fbank.py                      # Fbank / CMVN / Delta / Splice (NPU-safe)
│   └── adaptor.py                    # batch-only audio encoder + MLP projector
└── role_impl/
    ├── audio_encoder.py              # LlamaMoEASRAudioEncoderHook
    ├── sglang_backend_asr.py         # LlamaMoEAsrSglangBackend(SglangBackend)
    └── modeling/
        └── llama_moe_asr.py          # LlamaMoEASRForCausalLM(Qwen2MoeForCausalLM)
```

## 文件级映射

| 原文件 (mllm-infer-asr) | 新文件 (omni-flow) | 主要改动 |
|---|---|---|
| `src/llm/models/llama_moe_asr.py` | `role_impl/modeling/llama_moe_asr.py` | request_cache key `input_embedding` → `history_input_embs`; sample 返回字典对齐 omni-flow 约定 (`HISTORY_INPUT_EMBS_KEY` / `HISTORY_INPUT_HASH_IDS_KEY`); 新增 `embedding_lookup` 方法 |
| `src/processors/llama_moe_asr/encoder.py` | `encoder/encoder.py` | 统一三种 encoder 的 batch-only 输出为 `AudioEncoderModelOutput(hidden, valid_mask)`，删除训练和旧调用接口 |
| `src/processors/llama_moe_asr/llama_moe_asr_processor.py` (Fbank/CMVN/Delta/Splice 段) | `encoder/fbank.py` | 去掉 `torch.cuda.amp.autocast` 改为 `torch.no_grad()`; 备注 NPU `torch.fft.rfft` 兼容性 |
| 同上 (LongCatSAdaptor / AdaptorConfig 段) | `encoder/adaptor.py` | `forward` 只接受 `[B,T,F] + mask`，一次调用 encoder/projector 并保留请求边界 |
| 同上 (LlamaMoEASRProcessor / EncoderProcessorPool) | `role_impl/audio_encoder.py` | 实现模型专用 `AudioEncoderHook`; 通用 `BatchedAudioEncoderRole` 负责攒批、线程与共享内存输出 |
| `src/ensembles/llama_moe_asr/llama_moe_asr.py` | `entry.py` (HTTP) + `graph.py` (拓扑) + `role_impl/sglang_backend_asr.py` (LLM 后端覆写) | ensemble 的请求处理流程被拆解到 graph 节点; FluentLlmBackend → SglangBackend 子类 |
| `src/ensembles/llama_moe_asr/llama_moe_asr.yaml` | `config_sglang.yaml` | `attention-backend: flashinfer` → `ascend`; `cuda-graph-max-bs` → `disable_cuda_graph`; `request_cache_input_names: input_embedding` → `history_input_ids` + `history_input_embs` |
| `server/llama_moe_asr/run.sh` | `start.sh` | Triton → omni-flow 启动脚本; CUDA 环境 → Ascend toolkit + sglangnpuenv |

## 关键设计决策

### 1. 后端切换 — FluentLlm → SglangBackend

mllm-infer-asr 中的 "fluentllm" 实质是项目分支命名,**底层运行的就是 sglang**
(模型文件 `llama_moe_asr.py` 直接 `from sglang.srt.* import`)。所以这次迁移不是
框架替换,而是 sglang-CUDA → sglang-NPU 的运行环境迁移加上服务编排层 (Triton →
omni-flow) 的替换。

omni-flow 复用 sglang `Engine`,通过 `OMNI_FLOW_ARCHITECTURES` +
`SGLANG_EXTERNAL_MODEL_PACKAGE` 环境变量驱动 sglang `ModelRegistry` 加载外部模型类。
模型类只需 (1) 子类化 sglang 模型基类、(2) 顶层声明 `EntryClass = [YourCausalLM]`、
(3) 把 modeling 包路径写到 `resource.yaml` 的 `env_vars` 里即可。

### 2. request_cache 字段重命名

`history_input_ids` 始终保存并直接传递模型真实 token IDs；
`history_input_hash_ids` 按 token 保存内容身份。ASR 音频 hash 与占位 token ID
不同，因此默认图和 history 图都在 `generate` 上绑定全局 `kv_cache`，由 MM
按内容 hash 匹配 KV。RequestCache 不再改写 SGLang/ForwardBatch 的 input IDs。

| mllm-infer-asr | omni-flow | 用途 |
|---|---|---|
| `input_embedding` | `history_input_embs` | LLM forward 的 `input_embeds` 来源 (prefill 阶段) / 上一步 sample 写回的 token embedding (decode 阶段) |

模型代码 (`role_impl/modeling/llama_moe_asr.py`) 中保留对旧 key 的 fallback
(`input_tensor_dict.get(HISTORY_INPUT_EMBS_KEY) or input_tensor_dict.get("input_embedding")`),
便于与旧 ckpt / 测试脚本兼容。

### 3. ASR 拓扑简化 (相对 longcat_next)

longcat_next 是多模 (text + image + audio 输入,可生图/出音的) 的图,
ASR 任务只需要 audio 输入 + 文本输出,因此去掉:

- `vision_encoder` role (无图像输入)
- `image_decoder` / `audio_decoder` role (输出是文本,不需要后处理)
- `mm_infos` / `image_tokens` / `audio_tokens` 字段 (无多模生成)

graph.py 的拓扑::

    entry.send_request(input_request)
        │
        ▼
    llm.parse_request → text_ids / audio / hash_id / pad_token_id / ...
        │
        └─► audio_encoder.encode(audio)  →  audio_emb (DynamicBatching)
        │
        ▼
    llm.join_input(text_ids, audio_emb, offsets, hash_ids, ...)
        │
        ▼
    llm.generate → output_text / output_tokens / step / finish
        │
        ▼
    entry._graph_call (wait_outputs=[...], finish_flags_or=[[finish]])

### 4. audio_emb 在 encoder 内拼接特殊 token

ASR 模型训练时的 LLM 输入序列约定为::

    [<mask_95>=99 | prompt_ids | <audio>=134 | audio_embs | </audio>=135 | <mask_96>=100]

``<mask_95>`` (T_USER) 是用户输入标记, ``<mask_96>`` (T_ASSISTANT) 是助手输出标记
(decode 触发), prompt_ids 是由 tokenizer 编码的识别提示文本 (默认中文:
"将这个语音的语音内容识别出来。注意输出文本需为口语格式。")。
omni-flow 的 `parse_request` 默认按 chat_template 拆出 text / audio 帧;考虑到 ASR 请求
通常无 chat prompt (仅一段音频),模型 Hook 在逐请求拆分后用 LLM 的
`embed_tokens.weight` 把上述特殊 token 的 embedding与音频塔输出拼成完整序列,作为 `audio_emb`
整体返回。`join_input` 直接读 `audio_emb.shape[0]` 推算 `extend_len`,完全兼容。

音频波形先在框架 batch 内 padding，一次执行 Fbank 和 Adaptor forward；Adaptor
返回 `[batch, time, hidden] + valid_mask`，Hook 再按 mask 恢复每条请求。GPU 可通过
`cuda_graph_feature_buckets` 配置静态特征长度并启用 CUDA Graph，NPU 使用 eager batch。

### 5. NPU 平台适配点

| 配置项 | GPU (longcat_next) | NPU (本例) | 说明 |
|---|---|---|---|
| `attention_backend` | `flashmla` / `flashinfer` | `ascend` | sglang npu 后端实现见 `sglang/python/sglang/srt/hardware_backend/npu/attention/ascend_backend.py` |
| CUDA graph | `cuda_graph_max_bs: 16` | `disable_cuda_graph:` | NPU 走 `npu_piecewise_backend` / `npu_graph_runner`, 调试期可先关 |
| 精度 | bf16 / fp8 | bf16 | 见下方 "FP8 在 NPU 上的支持现状" 一节 |
| `accelerator_kind` (resource.yaml) | `GPU` | `NPU` | omni-flow `cli.py` 已支持 NPU 资源类型 |
| 显存隔离 | `CUDA_VISIBLE_DEVICES` | `ASCEND_RT_VISIBLE_DEVICES` | resource.yaml 中各 role env_vars 指定 |
| Fbank FFT | `torch.fft.rfft` (cuda) | `torch.fft.rfft` (npu, op pack 9.x+) | 不可用时设 `feature_device: cpu` 走 CPU 提特征 |
| 通信 | NCCL | HCCL (`HCCL_CONNECT_TIMEOUT` 等) | `start.sh` 内已 source `Ascend set_env.sh` |

### 6. ASR 特殊 token id 透传

mllm-infer-asr 中硬编码 `T_AUDIO_START=134 / T_AUDIO_END=135 / T_USER=99 / T_ASSISTANT=100 / T_EOS=2`。
本次迁移把这些 id 提到 `config_sglang.yaml` 的 `backend_params` 中可配:

```yaml
# llm 段
audio_start_token_id: 134
audio_end_token_id: 135
eos_token_id: 2

# audio_encoder 段
audio_start_token_id: 134
audio_end_token_id: 135
user_token_id: 99
assistant_token_id: 100
```

- `audio_encoder` 用 `audio_start/end/user/assistant` 拼 audio_emb
  (序列: `[T_USER][prompt_ids][T_AUDIO_START][audio_embs][T_AUDIO_END][T_ASSISTANT]`)
- `sglang_backend_asr` 用 `audio_start/end` 注册到 `_resolve_modality_token_ids`
  的 audio 集合,让 `parse_request` 能识别 audio span
- `eos_token_id` 作为推理默认 stop token (由请求方在 sampling_params 中传入,
  与 mllm-infer-asr eval 脚本一致)

## 框架复用与通用扩展

音频路径复用 `compute_flow/encoder/audio_encoder` 的 Hook、DynamicBatching、CUDA Graph 与
MemoryManager 契约；通用 Role 增加了 worker 线程中的 NPU device 激活。其余主要模块复用:

- `omni_flow/compute_flow/llm/sglang_backend.py` (SglangBackend 基类)
- `omni_flow/compute_flow/llm/request_cache.py`
- `omni_flow/compute_flow/preprocess/preprocess.py` (PreprocessMixin)
- `omni_flow/compute_flow/utils/gen_page_ids.py`
- `omni_flow/control_flow_v2/*` (graph / runtime / discovery)
- `omni_flow/data_flow/*` (memory pool / tensor_meta)
- `omni_flow/deploy/launch/*` (cli / launch / worker)
- `omni_flow/utils/*`

sglang 侧仅依赖现有的 `Qwen2MoeForCausalLM` + `FusedMoE` + npu 后端,无需修改。

## 部署前 checklist

### FP8 在 NPU 上的支持现状

**硬件层面**: Ascend 910B 的 Cube 计算单元原生支持 FP16 / BF16 / INT8,在硅片
层面没有原生 FP8 (E4M3 / E5M2) matmul 指令——这与 H100 的 FP8 tensor core
有本质差别。910C/910D 等后续型号是否补齐 FP8 算力请以官方文档为准,本仓库不
对此做假设。

**软件层面 (sglang npu 后端)**: `grep -ri "fp8\|float8" sglang/python/sglang/srt/hardware_backend/npu/`
返回为空。NPU 后端实现的量化方法仅包括:

- `NPUW8A8Int8LinearMethod` / `NPUW8A8Int8DynamicLinearMethod` (INT8 静态/动态)
- `NPUW8A8Int8DynamicMoEMethod` (MoE INT8 动态)
- W4A16 (相关 helper)

没有对应 `Fp8LinearMethod` / `BlockFp8MoEMethod` 的 NPU 实现路径; sglang 的
FP8 quantization 代码都走 CUDA / triton kernel,无法在 NPU runner 上执行。

**结论**: 原 `format_hf_fp8_block` ckpt 不能直接在 NPU 上跑;两个选择:
1. **转 BF16** (本仓库默认): 用 dequant 工具回写,牺牲一些显存换可运行性
2. **转 INT8 W8A8**: 用 sglang quantization tool 重新量化到 INT8,可走 NPU 现有
   `NPUW8A8Int8LinearMethod` / `NPUW8A8Int8DynamicMoEMethod` 路径,推理吞吐更优,
   但需要校准数据集

如果后续 sglang npu 后端补齐了 FP8 实现,或者切换到支持 FP8 的硬件 (910C+),
重新切回 fp8 ckpt 只需要修改 `resource.yaml` 中的 `OMNI_FLOW_MODEL_ROOT` 路径。

### 必须项

- [ ] **FP8 → BF16 转码**: 原 mllm-infer-asr 用的是 `format_hf_fp8_block` ckpt
      (FP8 block quant),当前 sglang NPU 后端无 FP8 量化方法实现 (见 "FP8 在 NPU
      上的支持现状"),需要先转成 BF16; `resource.yaml` 中默认路径已改为
      `format_hf_bf16_block`,请确认实际存在该目录。
- [ ] **`audio/` 子目录权重**: ckpt_dir 下需有
      ```
      audio/
        ├── wav_preprocessor_config.json
        ├── adaptor_config.json
        ├── audio_encoder.pt
        └── audio_projector.pt
      ```
- [ ] **NPU 环境**: Ascend toolkit 8.5/9.0 + nnal + sglangnpuenv (位于
      `omni-flow-asr/sglangnpuenv/`) 已安装,`torch_npu` 可正常 import。
- [ ] **Redis**: 服务发现用,`start.sh` 默认连 `127.0.0.1:6379`。

### 建议校验项

- [ ] `torch.fft.rfft` 在当前 NPU op pack 上能否工作:
      ```python
      import torch, torch_npu
      x = torch.randn(1, 400, device="npu:0")
      print(torch.fft.rfft(x).shape)
      ```
      若失败,在 `config_sglang.yaml` 设 `audio_encoder.backend_params.feature_device: "cpu"`。
- [ ] sglang npu 后端是否支持 `Qwen2MoeForCausalLM` + `FusedMoE`:
      检查 `sglang/python/sglang/srt/hardware_backend/npu/moe/` 是否包含对应实现。
- [ ] `embed_tokens.weight` 在 ckpt 的 safetensors 中: encoder role 启动时会日志
      报告 `embed_tokens loaded from <path>`,若 warning `not found` 则特殊 token
      embedding 拼接会被跳过 (audio_emb 退化为仅 audio_embs),需要确认 ckpt 完整性。

## 运行方式

```bash
cd omni-flow
bash omni_flow/examples/llama_moe_asr/start.sh
```

测试请求 (单独终端):

```bash
bash omni_flow/examples/llama_moe_asr/request/request.sh /path/to/test.wav
```

返回流式 NDJSON,每行一帧:

- `{"kind": "wait", "data": {"output_text": "...", "output_tokens": [...], "step": N}}`
- `{"kind": "finish", "data": {"finish": true, "full_output_text": "完整识别结果"}}`

## 后续工作建议

1. **PD 分离**: 当前 graph 是单一 decode_group; 参考 `examples/deepseek_v2_llm_only/graph_pd.py`
   可加上 prefill_group 拓扑减少首 token 延迟。
2. **Batch bucket 调优**: 根据线上音频时长分布调整 `max_batch_size`、`max_wait_ms`
   和 `cuda_graph_feature_buckets`，平衡 padding 开销与吞吐。
3. **多卡 TP**: 当前 `tensor_parallel_size: 1`; 调大时需要同步把 `resource.yaml`
   中 `llm` role 的 `accelerator` 数量提升,并确认 sglang ascend backend 的 TP
   支持 (`distributed/parallel_state.py` 中的 HCCL 路径)。
4. **量化**: 等 sglang npu 后端 fp8/int8 支持完善后,可直接复用现有 ckpt 的
   block quant 配置。

## 文件清单

主要运行时 Python 文件:

```
__init__.py                                       (导出说明)
entry.py                                          (HTTP entry)
graph.py                                          (控制流图)
encoder/__init__.py                               (encoder 公开类导出)
encoder/encoder.py                                (DFSMN + Transformer + VGGTF audio encoder)
encoder/fbank.py                                  (Fbank / CMVN / Delta / Splice)
encoder/adaptor.py                                (LongCatSAdaptor)
role_impl/__init__.py                             (空)
role_impl/audio_encoder.py                        (LlamaMoEASRAudioEncoderHook)
role_impl/sglang_backend_asr.py                   (LlamaMoEAsrSglangBackend)
role_impl/modeling/__init__.py                    (空, sglang 通过 EntryClass 注册)
role_impl/modeling/llama_moe_asr.py               (LlamaMoEASRForCausalLM)
```

非 Python 资源文件:

```
config_sglang.yaml                                (sglang + NPU 配置)
resource.yaml                                     (Ray actor 资源声明)
start.sh                                          (启动脚本)
request/request.sh                                (测试请求)
```
