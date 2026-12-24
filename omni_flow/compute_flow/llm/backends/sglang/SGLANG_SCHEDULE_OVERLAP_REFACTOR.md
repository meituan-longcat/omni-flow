> 2026-10-21 更新：独立 `request_cache_feedback_names` 配置已移除。
> 下一步输入由 input/output 交集自动派生（排除 native IDs 和 history hash）；
> input-only 字段继续按默认值准备，output-only 字段不分配 GPU relay。
> GPU slot relay 仍服从原 scheduler 所有权和真实计算完成 fence。

# SGLang Schedule Overlap 下 Request Cache 的重构设计

## 1. 文档范围与最终结论

本文描述 OmniFlow 扩展 RequestCache 在以下三种执行形态中的统一数据契约：

- SGLang `schedule overlap`；
- 非 overlap 的 eager forward；
- eager 或 overlap 下的 CUDA Graph capture/replay。

本轮重构遵循四个核心原则：

1. 原生 token 仍完全使用 SGLang `FutureMap`；OmniFlow 不复制 scheduler，也不维护第二个 future cursor。
2. history 声明的 input/output 交集（排除 token/hash）进入 typed feedback ring。server-only 和 input-only 字段不进入 ring。
3. schedule staging、CUDA Graph 固定 buffer、future ring 和 CPU/history buffer 是四种不同所有权，不能复用同一 storage。
4. overlap 与非 overlap 共用同一份字段 schema、输入构造和 sample 校验；差异仅在相邻 step 的 feedback 是否经 future ring 运输。

当前实现入口：

- `omni_flow/compute_flow/llm/backends/sglang/request_cache.py`
- `omni_flow/compute_flow/llm/llm_backend.py`
- `omni_flow/compute_flow/llm/tts/backend.py`
- `sglang/python/sglang/srt/managers/scheduler.py`
- `sglang/python/sglang/srt/model_executor/model_runner.py`

## 2. SGLang 原生 schedule overlap

### 2.1 三代 batch 并行

开启 overlap 后，系统会同时推进三代 batch：

```text
schedule stream                    forward stream                 CPU/output processor
---------------                    --------------                 --------------------
schedule batch N+1
build ModelWorkerBatch
alloc FutureIndices
prepare batch-owned inputs
                     ----------->  wait(schedule stream)
schedule batch N+2                 resolve Omni typed futures
                                   resolve native token futures
                                   eager/CUDA Graph forward N+1
                                   sample N+1
                                   store native token future
                                   store Omni typed future
                                   enqueue D2H  ----------------> consume batch N
```

Python 调用先后并不足以保证正确性；真正的边界由 CUDA stream、event、tensor storage 所有权共同决定。

### 2.2 原生 `FutureMap`

`Scheduler.init_overlap()` 创建原生 `FutureMap`。其循环空间为：

```text
future_limit = max_running_requests * (3 + max_num_chunks)
future_buffer_len = future_limit + 2 * max_running_requests
```

其中 `max_num_chunks` 根据 context length 与 chunked prefill size 计算。额外空间用于覆盖 running decode 与多个 prefill chunk 同时在途的窗口。

非 speculative 路径的主要数据结构为：

- `future_ct`：原生环形分配游标；
- `token_ids_buf[future_buffer_len]`：`int64` sampled token ring；
- `FutureIndices.indices`：本 batch 的 GPU slot index；
- `FutureIndices.interval`：producer store 使用的连续 slice。

`alloc_future_indices(bs)` 从 slot 1 开始分配，scheduler 将 consumer 的 future token 编码为负数 `-indices`。`resolve_future()` 在 forward stream 上把负 token 原地替换为 `token_ids_buf` 中的真实 token。

speculative 路径还会延迟创建：

- `topk_p_buf`
- `topk_index_buf`
- `verified_id_buf`
- `new_seq_lens_buf`
- 可选 `hidden_states_buf`

本轮 typed RequestCache 首版明确不支持 speculative decode，避免把 accepted-token 语义错误等同于普通一行一 token 的 feedback。

### 2.3 必须保持的 resolve 顺序

OmniFlow 必须在原生 resolve 之前读取负 token 引用：

```python
resolve_request_cache_futures(model_worker_batch)
future_map.resolve_future(model_worker_batch)
```

原因是第二步会原地修改 `model_worker_batch.input_ids`。顺序反转后将无法知道哪些 row 引用了上一批 future，也无法正确处理 mixed batch 中 future row 与普通 row 的组合。

### 2.4 normal sample 与 grammar delayed sample

普通采样路径：

```text
forward_batch_generation
  -> native FutureMap.store_to_map
  -> RequestCache.store_request_cache_futures
  -> copy_to_cpu
```

grammar/structured-output overlap 会返回 `delay_sample_func`。真正采样发生在 `Scheduler.launch_batch_sample_if_needed()`，因此 delayed 路径必须执行完全相同的 publish 顺序：

```text
delay_sample_func
  -> native FutureMap.store_to_map
  -> RequestCache.store_request_cache_futures
  -> copy_to_cpu
  -> release delayed closure/logits
```

两条路径统一经过 `Scheduler.store_batch_result_in_overlap()`。typed store 必须早于 D2H，否则下一 forward 可能等待尚未发布的 feedback；也不能在 delayed closure 执行前提前 store。

## 3. Buffer 与所有权

### 3.1 SGLang CUDA Graph 固定 buffer

SGLang `DecodeInputBuffers` 会按 capture bucket 创建固定地址数据，主要包括：

- `input_ids`
- `input_embeds`
- `req_pool_indices`
- `seq_lens` 与 CPU 镜像 `seq_lens_cpu`
- `out_cache_loc`
- `positions`
- `mrope_positions`
- `num_token_non_padded`
- `custom_mask`
- `next_token_logits_buffer`
- Mamba tracking buffers
- DP global token-count buffers
- encoder length buffer
- PP proxy tensors
- ngram embedding metadata
- attention backend 自己的 indices、offset、workspace、LSE/logits 等 buffer

这些 buffer 地址在 capture 后必须稳定。replay 只能更新内容，不能把某个 request、某个临时 batch 或某次 sample 的 tensor 地址绑定进去。

### 3.2 OmniFlow batch-owned staging

`ModelWorkerBatch.request_cache_input` 和 `ForwardBatch.request_cache_input` 是 scheduler 到 worker、worker 到 model 的正式数据字段。

每个 scheduled batch 都拥有自己的 staging：

- DECODE/IDLE：根据当前 row 数新分配；
- EXTEND/MIXED：从 direct input、history 与模型派生规则组装；
- staging 不挂到 `Req.output_cache_dict`，也不持有上一次 sample 的 view；
- batch 生命周期由 SGLang 的 `batch_record_buf` 和 `record_stream` 共同保护。

`batch_record_buf` 只能延长 Python tensor 对象生命周期，不能阻止另一 batch 写同一 storage。因此“保留引用”不能替代 batch-owned allocation。

### 3.3 `FeedbackFutureMap`

OmniFlow 使用独立 typed storage，但复用原生 slot namespace：

```python
FeedbackFutureMap(
    future_buffer_len=native_future_map.future_buffer_len,
    device=run_device,
    specs=feedback_specs,
)
```

关键约束：

- 没有 `future_ct`；
- 没有 `alloc_future_indices()`；
- store 只接受原生 `FutureIndices.interval`；
- resolve 只接受从负 token 捕获的原生 `indices`；
- 每个字段的 buffer shape 为 `[future_buffer_len, dim]`；
- resolve 使用 advanced indexing，返回 batch-owned gather tensor，不返回 ring view。

store 先对所有 required 字段做事务式校验，再逐字段 `copy_`。因此即使 producer 是 CUDA Graph 静态输出 view，下一次 replay 也不会覆写 ring 中已发布的数据。

### 3.4 OmniFlow CUDA Graph input buffer

`RequestCache.cuda_graph_input_buffers` 与 schedule staging 分离，并在 `init_buffer()` 时一次分配。容量至少覆盖：

- `chunked_prefill_size` 或 `max_prefill_tokens`；
- `cuda_graph_max_bs`；
- 显式 `cuda_graph_bs` 的最大 bucket。

capture 时 `cuda_graph_capture_one_batch()` 只把固定 slice 绑定到 `ForwardBatch.request_cache_input`。

replay 使用 `stage_cuda_graph_inputs()`：

1. 在任何写入前校验所有 key、shape、dtype、device 和 capacity；
2. 将整个 `[0:capture_rows)` 重置为字段 `fill_value`；
3. 将有效 `[0:raw_rows)` 从 batch staging copy 到固定 buffer；
4. 返回固定地址 slice 给 graph；
5. 未声明 tensor key 直接报错；仅允许显式非 tensor metadata 旁路保留。

每次重置 padding 是必要条件：否则大 bucket replay 后再运行小 batch，会读到上一批遗留 row。

### 3.5 sample、CPU/history 与 server buffer

`batch_result.output_tensor_dict` 是 sample 产生的 GPU 字典。其 tensor 可能是：

- 新分配 tensor；
- logits/hidden-state 的 view；
- CUDA Graph 固定输出 view；
- 与 native sampled token alias 的 tensor。

typed ring 将它们一律视为 borrowed producer，并在 forward stream 上 `copy_` 获得所有权。

CPU/history 与 server output 是另一条通路：

- `audio_codes`、`multi_tokens`、`thinker_hidden_states` 等经 D2H/持久化交给上层；
- history/KV append 只在 sample/forward 已完成后写入；
- CPU/history 不能作为 overlap 下一步 GPU forward 的 fallback；
- “buffer 已分配”不等于“该 key 的所有 row 已有效写入”。

## 4. 旧实现数据覆写的根因

旧实现把 producer tensor/view 保存到 request 级状态，缺少独立的 slot 与完成 fence。以下情况会破坏正确性：

1. scheduler 正在准备 N+1 时，batch N 的 sample 尚未完成，CPU history 不可用；
2. 多个动态 batch 复用同一 staging，schedule stream 覆写 forward stream 尚未消费的数据；
3. CUDA Graph output 是固定 view，下一 replay 原地覆写上一 batch 结果；
4. `.to(dtype)` 在 dtype 不变时可能返回原 tensor，随后 EOS mask 原地改坏 native sampled token；
5. normal sample 发布了扩展字段，但 delayed grammar 分支漏发布；
6. 用 `reqs[0]` 判断整批字段存在，混合 request/filter/reorder 后出现漏字段或错行；
7. graph replay 对缺失 key 执行 `continue`，导致上一 replay 的内容泄漏；
8. 自建 Omni ring cursor 无法跟随 SGLang filter、merge、chunk、idle 和 reorder。

这些问题不能靠零散 `clone()` 根治，必须同时明确字段语义、slot identity、buffer owner 和发布时刻。

## 5. 当前数据流

### 5.1 overlap 初始化

```text
Scheduler.init_overlap
  -> create native FutureMap
  -> ModelRunner.init_request_cache_overlap(native_future_map)
  -> RequestCache.init_request_cache_overlap
  -> create FeedbackFutureMap using native future_buffer_len
```

没有 feedback spec 时不创建 typed ring，但原生 token overlap 保持不变。

### 5.2 schedule 阶段

```text
ScheduleBatch.get_model_worker_batch
  -> alloc native FutureIndices
  -> prepare_request_cache_inputs
     -> DECODE/IDLE: allocate current-batch staging
     -> EXTEND/MIXED: read direct/history into current-batch staging
```

schedule 阶段只准备当前 batch 的初始值，不能假定 producer 已完成。

### 5.3 forward 阶段

```text
forward_stream.wait_stream(schedule_stream)
  -> capture FeedbackInputRefs from negative input_ids
  -> gather typed feedback by native indices
  -> overlay only future rows (torch.where mask)
  -> resolve native history_input_ids from token_ids_buf
  -> run model fill_input_buffer_decode for derived fields
  -> native FutureMap.resolve_future mutates input_ids
  -> eager forward or CUDA Graph replay
```

MIXED 模式只覆盖 mask 为 true 的 future row，普通 prefill/direct row 保持 schedule 阶段值。纯 EXTEND 不做无意义的大维 feedback gather。

### 5.4 producer 发布

```text
sample complete
  -> native token future store
  -> typed feedback validation + ring copy
  -> D2H/history/server relay
```

同一 batch 只使用 scheduler 为它分配的 `FutureIndices`。不能按 request id 保存“最近值”，也不能按本地 batch 次数推导 slot。

### 5.5 非 overlap

非 overlap 不创建 `FeedbackFutureMap`。它仍使用：

- 相同的 typed layout 与输入 default；
- 相同的 batch-owned输入构造；
- 相同的 sample 输出校验；
- 相同的 CUDA Graph fixed staging；
- 相同的 history/server sink。

模型接口不区分两套 schema。运输策略类似 SGLang token：non-overlap 直接使用同步结果，overlap 通过 future namespace 对齐。

## 6. 显式 RequestCache schema

### 6.1 配置字段

typed RequestCache 配置必须是自闭合的：

```yaml
request_cache_config:
  request_cache_name_dtype_dim:
    - "field_name,bfloat16,4096"
  request_cache_input_names: ["field_name"]
  request_cache_output_names: ["field_name"]
  request_cache_server_output_names: []
  request_cache_input_defaults: {}
```

规则如下：

- `request_cache_name_dtype_dim` 为每个 tensor 声明唯一的 name/dtype/dim；
- input/output/server 中出现的 tensor 必须在 layout 中声明；
- server output 必须是 output 的子集；
- GPU relay 由 input/output 交集自动派生，字段必须在 layout 中声明；
- `history_input_ids` 与 `history_input_hash_ids` 不能作为 typed feedback；
- duplicate、unknown、dtype/dim 冲突在启动时 fail fast；
- 不维护独立 feedback 配置；旧字段配置在启动时被拒绝；
- 不使用 class attribute 与 YAML 静默 union。

### 6.2 字段分类

| 类别 | 典型字段 | producer | consumer | 进入 typed ring |
| --- | --- | --- | --- | --- |
| 原生 token | sampled token / `input_ids` | sampler | 下一 decode | 否，使用原生 `FutureMap` |
| required feedback | `history_input_embs`（TTS、Persona、LongCat Next 等） | model sample | 下一 decode model | 是 |
| history/KV identity | `history_input_hash_ids` | token 或完整模态 state | history/KV | 否 |
| server-only output | `audio_codes`、`audio_tokens`、`multi_tokens` | sample | CPU/server | 否 |
| direct input | prompt embedding、外部 feature | request/history | prefill model | 否 |
| derived input | positions、mRoPE、deepstack、控制字段 | metadata/model hook | current forward | 否 |
| input-only mask | `multimodal_fill_mask` | request/token rule | current forward | 否 |

同名 `history_input_embs` 不天然是 feedback。若 decode 可从 native token、ngram table 或 metadata 确定性重建，应将它声明为 input-only，避免每步搬运大 tensor。

### 6.3 `FeedbackTensorSpec`

运行时固定行契约为：

```python
FeedbackTensorSpec(
    name="history_input_embs",
    dtype=torch.bfloat16,
    dim=4096,
    fill_value=0,
)
```

当前只支持 fixed-width token-major `[rows, dim]`。ragged 字段必须先变成 fixed values 加 length/offset，或保留在 history/server 路径。

### 6.4 required、derived 与 default

- feedback spec 全部为 required：sample 后缺 key、少 row、shape/dtype/device 不符立即报错；
- derived 字段由 model hook 按当前 batch 重建；
- direct/history 字段按 request 逐行读取，不能只检查首个 request；
- graph active row 与 padding row每次都按 default 初始化；
- prefill-only batch 没有 sample 时不要求 producer feedback；真正进入 decode 时再验证。

## 7. TTS 与 Persona 的完整配置

### 7.1 TTS/Talker

TTS YAML 必须完整声明：

```yaml
request_cache_name_dtype_dim:
  - "history_input_ids,int32,1"
  - "history_input_hash_ids,int32,1"
  - "history_input_embs,bfloat16,<model_hidden_size>"
  - "audio_codes,int64,<codebook_width>"
request_cache_input_names:
  - history_input_ids
  - history_input_embs
request_cache_output_names:
  - history_input_ids
  - history_input_hash_ids
  - history_input_embs
  - audio_codes
request_cache_server_output_names:
  - audio_codes
```

`TtsSglangBackend._configure_request_cache_config()` 只校验原始 YAML 与模型实际 hidden size/codebook width 一致，不补字段。这样通用 history binding 不能把不完整配置伪装成有效配置。

Qwen3-Omni Talker 还必须显式声明 `qwen3_omni_talker_mrope_positions,int64,3`，并把它放入 input/output。该字段属于 input/output 交集，按同一契约进入 GPU relay。

### 7.2 PersonaPlex

Persona YAML 显式声明：

- `history_input_ids,int32,1`
- `history_input_hash_ids,int32,1`
- `history_input_embs,bfloat16,4096`
- input：ids + embedding
- output：ids + hash + embedding
- 派生 GPU relay：embedding，以及 hook 声明的 user/model code rows

Moshi hook 注册 user/model code rows 为 history input/output；audio codes 为 server output。下一帧 input join 完成 cb0 后写入完整 embedding，forward 不保留旧历史修补分支。

## 8. Hash 契约

本实现不再增加 `request_cache_hash_policy`。

统一规则：

- `history_input_hash_ids` 规范为 `torch.int32 [N, 1]`；
- 纯文本模型允许省略重复 hash，由框架从 native sampled token 补齐；
- 复杂模态模型必须由 model sample 返回覆盖完整 state row 的稳定 hash；
- framework 优先使用模型返回值，不改写完整模态 hash；
- hash 在 server EOS mask 前计算，server-side `-1` 等展示值不改变 history/KV identity。

需要完整 state hash 的典型模型：

- Qwen3-Omni Talker：主 token 加 15 个 residual codebook；
- Qwen3-TTS：完整 codec state；
- Fish Speech S2-Pro：semantic + codec state；
- LongCat Next：text token + 8-codebook `multi_tokens` + 影响 embedding 的模态/ext_ids 控制值；
- PersonaPlex：完整模型 code state。

MiniCPM Talker 是单 codebook，可直接从 sampled token 生成 hash，但 `audio_codes` 必须 clone 后再做 EOS mask，避免修改 native sampled token。

由于不再通过策略字段区分纯文本和复杂模态，复杂模型“必须产出完整 hash”由模型契约测试保证，不能依赖静默 fallback 来发现漏实现。

## 9. 字段生命周期

以最终注册后的 history schema 为准，不按模型名称选择 relay 策略：

- input/output 交集：sample 产出、写 history，并中转给下一 forward；
- input-only：prefill/history 提供；生成行按 schema 默认值写入，不分配 relay；
- server-only：只送下游，不为它创建 history 输入或 relay；
- token/hash：分别使用原生 token 通路和 history 内容身份。

Qwen3 Omni deepstack 和 Talker 的 prompt 条件属于 input-only。PersonaPlex
的 embedding 与 user/model codes 都进入 history；只导出 audio codes 给 graph。
同一字段被下游和下一步共同使用时，可以同时属于 server output 和 history。

## 10. Fail-fast 兼容边界

当前支持：

- overlap 与非 overlap；
- normal decode；
- prefill 后 decode；
- CUDA Graph fixed input staging；
- grammar delayed sample；
- mixed batch 的 future mask overlay；
- DP idle 的空 row；
- scheduler filter/reorder/merge 后按原生 future index gather。

当前明确拒绝或限制：

- speculative decode + typed request-cache input；
- dLLM multi-token CUDA Graph row；
- two-batch overlap + typed request-cache input；
- pipeline parallel overlap，遵循 SGLang 自身限制；
- ragged feedback；
- 未定义 verified/accepted-token 对齐规则的 EAGLE feedback；
- FluentLLM fork 的 typed schedule-overlap relay。其相关配置当前必须关闭 overlap；
- graph capture capacity 小于实际 token row；
- model hook 返回未声明 tensor key。

TP 下每个 rank 必须使用相同 native future indices 并产出一致 schema。若某字段只在 rank 0 生成，必须在 publish 前显式 broadcast，不能依赖 Python request state。

## 11. 测试矩阵

核心 CPU seam 位于：

- `omni_flow/compute_flow/llm/backends/tests/test_request_cache_schedule_buffers.py`
- `omni_flow/compute_flow/llm/backends/tests/test_request_cache_direct_inputs.py`
- `omni_flow/compute_flow/llm/tts/test_modeling.py`

覆盖矩阵：

| 场景 | 必须验证的结果 |
| --- | --- |
| native interval store | typed ring 不维护本地 cursor |
| filter/reorder resolve | 只按原生 future indices 对齐 |
| producer static view | store 后覆写 producer 不影响 ring |
| batch A/B 同时在途 | staging storage 相互独立 |
| required key/row/shape/dtype/device 错误 | 写 ring 前事务式失败 |
| graph 大 bucket 后小 batch | padding 每次重置，无 stale row |
| graph replay | 固定地址不变，schedule staging 与 graph storage 分离 |
| MIXED 正/负 token row | 只覆盖 future mask row |
| IDLE 0 row | 不读未定义 storage，不残留上一批 |
| input resolve 顺序 | custom resolve 早于 native in-place token resolve |
| normal sample | native + typed store 均早于 D2H |
| delayed grammar sample | closure 后发布，顺序与 normal 相同 |
| overlap/non-overlap | 相同 schema 下模型输入等价 |
| TTS YAML | layout/input/output/server/feedback 自闭合 |
| Persona YAML | 标准 history schema 完整 |
| MiniCPM EOS | audio code mask 不修改 native token |
| 多 codebook hash | 首 token 相同、residual 不同时 hash 不同 |

运行测试时必须让仓库 SGLang 优先于 site-packages：

```bash
PYTHONPATH="$PWD/sglang/python:$PWD${PYTHONPATH:+:$PYTHONPATH}" \
  pytest -q omni_flow/compute_flow/llm/backends/tests/test_request_cache_schedule_buffers.py \
            omni_flow/compute_flow/llm/backends/tests/test_request_cache_direct_inputs.py
```

否则可能导入系统安装的 SGLang，产生错误的假通过或假失败。

## 12. Code review 不变量

后续修改必须保持以下不变量：

1. Omni feedback 不创建独立 future allocation cursor。
2. typed resolve 始终早于原生 token in-place resolve。
3. normal 与 delayed sample 都先发布 native/typed future，再 D2H。
4. future ring store 始终 copy，不保存 producer view。
5. schedule staging 按 batch 独占；CUDA Graph buffer按 capture bucket 固定地址。
6. graph replay 每次初始化 active 与 padding row，禁止 missing-key `continue`。
7. 所有 sampled next-input 字段必须在最终 history schema 的 input/output 中声明。
8. GPU relay 集合仅由 history input/output 交集派生，排除 token/hash。
9. overlap 与非 overlap 不分叉模型 schema。
10. CPU/history/server sink 不承担相邻 GPU forward relay。
11. 复杂模态 hash 覆盖完整 state，并由模型级测试锁定。
12. 新增 speculative、TBO、ragged 或多 token row 支持前，必须先定义 slot/row 对齐语义，再解除 fail-fast。

