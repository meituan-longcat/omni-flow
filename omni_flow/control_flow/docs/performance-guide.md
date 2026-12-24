# OmniFlow 性能分析指南

本文给出一套可复用的端到端性能分析流程，并记录 2026-08-17 对
`examples/personaplex` 的实际分析结果。目标是先得到可信、可比较的数据，再决定优化
模型计算、数据面还是控制面。

## 快速开始

服务启动后，为一次负载打开独立采样窗口：

```bash
python3 -m omni_flow.control_flow_rust.sdk.timeline_analyze profile-start \
  --url http://127.0.0.1:8181/timeline \
  --session my-model-baseline

# 在这里运行 request.sh 或 benchmark。

python3 -m omni_flow.control_flow_rust.sdk.timeline_analyze profile-stop \
  --url http://127.0.0.1:8181/timeline \
  --session my-model-baseline \
  --output /tmp/my-model-baseline.json \
  --budget-ms 80
```

`profile-stop` 默认输出三部分：

1. 各 role/interface 的 `total`，按 p90 排序，并标出超预算项；
2. 最慢的内部区间，用于定位计算、排队、传输或下游反压；
3. `#` 开头的数值指标。名称以 `_ms` 结尾时按毫秒显示并优先按 p90 排序，其余保持
   原始单位。

已有报告可以重复分析，不需要重跑模型：

```bash
python3 -m omni_flow.control_flow_rust.sdk.timeline_analyze report \
  /tmp/my-model-baseline.json --budget-ms 80 --top 20
```

只看进程启动以来的当前快照：

```bash
python3 -m omni_flow.control_flow_rust.sdk.timeline_analyze snapshot \
  --url http://127.0.0.1:8181/timeline --window w60
```

profile 默认保留逐请求原始 timeline。需要确认两个 span 是否实际重叠时，可以直接从
命令行列出并读取，不必进入 WebUI：

```bash
python3 -m omni_flow.control_flow_rust.sdk.timeline_analyze trace-list \
  --url http://127.0.0.1:8181/timeline
python3 -m omni_flow.control_flow_rust.sdk.timeline_analyze trace \
  --url http://127.0.0.1:8181/timeline \
  --trace-id '<session_id>:<gc_id>' \
  --output /tmp/one-request.json
```

## 推荐实验顺序

### 1. 明确业务时钟和预算

吞吐模型通常关注请求级 TTFT、TPOT 和端到端延迟。实时音频模型还必须满足帧预算：

```text
frame_budget_ms = frame_samples / sample_rate * 1000
```

例如 PersonaPlex 每帧 1920 samples、24 kHz，因此预算是 80 ms。只要稳态关键路径
p50 持续超过 80 ms，即使短请求最终成功，也会按帧持续积压。

### 2. 分开冷启动和稳态

至少运行三轮：

- 冷启动：服务 ready 后的第一次业务请求；
- warmup：使用与正式请求相同的模态、shape 和 graph 路径；
- 稳态：在新的 profile session 中采集，避免冷启动样本污染分位数。

冷启动可能包含 CUDA kernel/JIT、流式 codec state、共享参数映射和内存池首次访问。
不要用累计窗口 `cum` 判断稳态；优先用独立 profile session。

### 3. 同时保留客户端墙钟

timeline 描述服务内部 span，但无法独自解释客户端主动 pacing、网络等待和连接关闭。
客户端至少应报告：连接、首文本、首音频、输入 commit、flush 完成、commit 后 drain、
总墙钟和 RTF。全双工模型的首输出可能早于 commit，所以“commit 到首包”不是通用 TTFT。

### 4. 从关键路径向内展开

建议按以下顺序阅读：

1. `role/interface/total`：确认哪个 role 超预算；
2. 业务自定义区间：确认计算主体；不要默认把 `iface_begin→iface_end` 当作纯业务计算；
3. `dynamic_batch_*`：区分排队和实际 forward；
4. `sglang_*`：区分调度前处理、TTFT、流式回调和 scheduler drain；
5. `_upstream_send→_start`、`downstream_dispatch_wait`：识别传输和反压；
6. `#..._ms`：对照底层 RPC/队列埋点，但不要把 value 当作秒再次乘 1000。

相邻区间可能并行，不能简单求和当作端到端耗时；应以 `total` 和图依赖关系确定关键
路径。跨进程 wall-clock 区间还可能包含时钟偏差，微秒级差异不宜过度解释。

## PersonaPlex 实测记录

环境：单机两张 NVIDIA H20-3e，资源配置实际把 Moshi、Mimi encoder 和 Mimi decoder
放在 GPU 0；GPU 1 空闲。模型为 `moshiko-pytorch-bf16`，帧周期 80 ms。

### 客户端结果

使用 0.768 秒输入、无 silence tail 的成功稳态请求：

```text
connect=2.2ms
first_text=193.3ms
first_audio=349.5ms
commit=803.2ms
flush=1749.1ms
post_commit_drain=945.9ms
wall=1749.5ms
RTF=2.28x
```

另一轮稳态墙钟为 2.10 秒，GPU 的 1 秒采样峰值只有约 23% SM、6% memory
utilization。粗粒度 GPU 利用率不能证明 kernel 本身低效，但表明大量墙钟不在持续饱和
GPU 计算中。

### 稳态 timeline

下表为同一隔离 profile 窗口中的代表性结果：

| 阶段 | avg | p90 | 80 ms 预算判断 |
|---|---:|---:|---|
| `moshi/parse_request total` | 151.75 ms | 178.42 ms | 超预算 |
| `moshi/generate total` | 125.39 ms | 150.22 ms | 超预算 |
| SGLang generation TTFT | 67.20 ms | 72.87 ms | 接近预算上限 |
| `mimi_encoder total` | 26.12 ms | 28.44 ms | 预算内 |
| Mimi encoder forward | 15.08 ms | 17.57 ms | 预算内 |
| `mimi_decoder total` | 18.04 ms | 19.26 ms | 预算内 |
| Mimi decoder forward | 约 8–10 ms | — | 预算内 |

Moshi generate 内部主要包括约 67 ms SGLang TTFT，以及平均 38.87 ms 的
`sglang_first_stream_callback→sglang_stream_finished`。最初把 `parse_request total`
解释成解析开销是错误的：增加 `request_materialized`、`request_normalized`、
`audio_staged`、`request_wrapped` 四个业务点并查看单请求原始 trace 后，稳态结果为：

| `parse_request` 阶段 | 优化前 avg | 共享 tensor 后 avg |
|---|---:|---:|
| 输入解引用 | 0.09 ms | 0.09 ms |
| 请求规范化/JSON | 0.30 ms | 0.30 ms |
| 音频 staging | — | 0.81 ms |
| 输出 wrap | 0.13 ms | 0.06 ms |
| 下游 dispatch | 26.40 ms | 24.73 ms |
| 最后业务点到 `iface_end` | 130.81 ms | 141.43 ms |

共享 tensor 避免逐帧序列化 1920 个 Python float，使 dispatch 平均下降约 1.67 ms
（6.3%），但 staging 本身约增加 0.74 ms，属于小幅优化，不是百毫秒问题的答案。

原始 trace 给出了关键证据：某一稳态帧在 `1.52 ms` 已 yield、`28.67 ms` 已完成
dispatch；同一帧的 `generate` 在 `140.21 ms` 结束，随后 `parse_request` 才在
`140.52 ms` 记录 `iface_end`。即 parse generator 在业务输出后等待控制流的
lease/descendant 生命周期闭合，而且这段等待与 generate 实际并行。它会把 parse 的
interface lifecycle 拉长，但不表示 Python parser 占用 CPU 约 140 ms，也不能与 generate
耗时直接相加。

因此当前真正应优先优化的是 Moshi 单帧生成路径，而不是 JSON parser 或 Mimi codec。

最初把 SGLang 日志中的 `#new-token: 64` 解释为 transformer 每帧重算 64 个位置也是
错误的。`PrefillAdder._update_prefill_budget` 会用 `ceil_paged_tokens` 把一个位置按
`page_size=64` 向上取整；该字段是调度预算统计，不是实际 forward token 数。判断实际
重算范围应使用 OmniFlow 下发的 `prefix_len/extend_len` 和 SGLang batch 内部的
`extend_num_tokens`。

PersonaPlex 修复前没有向 `generate` 传 `kv_prefix_len`。history 包含最后一个 sampled
row，但它尚未作为下一轮输入 forward，因此不变量是 `history_len = kv_len + 1`；Backend
却按默认值 `kv_prefix_len=prefill_len` 查询了一个并不存在的短页 content id，导致活动
短页无法复用。修复为 join/merge 直接返回 `history_info` prefix match 的
`total_len`，graph 再原样传给 `generate`；在 PersonaPlex 协议下该权威返回值
恰好是首帧 `0`、稳态 `history_len-1`。三次 0.8 秒独立请求的 timeline 变化为：

| 指标 | 修复前 | 修复后 |
|---|---:|---:|
| `extend_len` avg / max | 5.45 / 11 | 1 / 1 |
| `prefix_len` avg / max | 0.55 / 3 | 5 / 10 |
| SGLang TTFT avg | 65.15 ms | 57.32 ms |
| SGLang TTFT p90 | 68.46 ms | 58.38 ms |

修复后每帧仍显示为新的 SGLang `Prefill batch`，因为每个音频帧是独立 graph call 和新的
SGLang request；其 forward mode 是单位置 `EXTEND`，不是长驻 request 的 `DECODE`。
这已经实现“一个 query 位置 + 历史 KV”的计算语义，但尚未获得 decode CUDA graph/kernel
路径。若要进一步切到真正的 SGLang `DECODE` 调度，需要长驻生成请求以及逐步注入下一帧
用户音频的接口，不能仅靠修改 `page_size` 或把一个 graph 输出接到同一次 graph 的输入。

### 逐帧 join 和 pending-tail 协议

只在首帧执行 join 也不正确。Moshi 的 delay pattern 使本轮 sampled row 在产生时还缺少
下一帧才到达的 user codebook 0，因此 history 始终带有一个 pending tail：

```text
进入第 N 帧：history_len=H，已计算 KV 长度=H-1
join_input：用本帧 user cb0 补全并原位替换 history[H-1]
generate：复用 KV[0:H-1]，只 EXTEND history[H-1]
sample：追加一个新的 pending tail，history_len 变为 H+1
```

不能只在 model `forward()` 临时修改 feedback embedding：那会让实际输入内容和 history
hash/KV identity 不一致，重放或命中缓存时得到错误语义。现在 graph 显式在每帧调用
`join_input`，后者同时更新 embedding、audio codebook 行和 hash，然后返回
`prefill_len=H`。`kv_prefix_len` 不再在 Moshi role 中用 `H-1` 独立推导，而是采用
尾行截断后 history match 返回的真实 token 长度；首帧调用通用 `join_input`，同样采用
其 history match 输出（新 session 为 `0`）。graph 只负责把该参数直传给 `generate`。

2026-08-17 在启动后 warmup 三次，再以 0.8 秒输入、`--no-pace`、无 tail 采集 11 帧：

| 阶段 | avg | p90 |
|---|---:|---:|
| 客户端 TTFA | 299.4 ms | — |
| 客户端 E2E | 1712.4 ms | — |
| `join_input` interface lifecycle（采集时名为 `join_frame`） | 21.85 ms | 24.84 ms |
| `join_input` 业务体 (`iface_begin→iface_end`) | 13.96 ms | 17.22 ms |
| history row read RPC | 1.71 ms | 2.49 ms |
| pending tail append RPC | 3.34 ms | 4.03 ms |
| Moshi generate lifecycle | 98.71 ms | 103.86 ms |
| SGLang TTFT | 57.24 ms | 58.14 ms |
| Mimi encode lifecycle | 29.01 ms | 31.46 ms |
| Mimi decode lifecycle | 18.73 ms | 21.68 ms |

日志中的 cached-token 按帧为 `0,1,...,10`，而逻辑 extend 始终为一个位置，证明活动
history/KV prefix 正在逐帧复用。`#new-token: 64` 仍只是 page-size 对齐后的调度预算。

为避免以后通过总耗时减 RPC 猜测 join 的内部成本，PersonaPlex `join_input` 额外记录了
`pending_plan_ready`、`pending_row_read`、`pending_embedding_ready`、
`pending_tail_truncated`、`pending_tail_appended` 五个阶段点。直接运行
`python3 omni_flow/control_flow/timeline/analyze.py ...` 也已支持；若机器上 `python` 指向缺少
项目依赖的旧解释器，应明确使用服务所用的 `python3`。

后续需要优先验证：

- 单位置 `EXTEND` 与长驻 `DECODE` kernel/CUDA graph 的实际耗时差距；
- 长驻请求等待下一音频帧时如何释放调度资源，以及如何在 decode 前更新 feedback embedding；
- lease/descendant 收尾应增加独立指标，并把“首个业务输出 ready”和 `iface_end` 分开展示，
  防止把接口生命周期误判为用户代码执行；
- 当前 `attention_backend: triton` 和模型自定义 forward 下，CUDA graph 是否实际覆盖
  关键路径；配置只禁用了 piecewise graph，但日志仍显示普通 graph capture；
- 同会话严格逐 graph-call 串行是否必要，能否在保持 codec/KV 顺序的前提下流水化前处理。

### 冷启动和长请求失败

第一帧冷启动观测到：

- Mimi encode forward：3.216 秒，稳态约 15 ms；
- 首次 Mimi decode：约 953 ms，稳态约 8–10 ms；
- 首次共享 history/global parameter 映射也产生明显额外等待。

4.352 秒输入加 1 秒 tail 的请求在 34.41 秒后失败，客户端报
`WebSocket closed before the flush completed`。原因链路是：

1. 客户端每 80 ms 发送一帧；
2. 服务处理能力慢于帧时钟，16 帧的 `OrderedRealtimeGraphQueue` 被填满；
3. WebSocket 读循环在 `await frames.submit(...)` 上阻塞；
4. 同一个读循环无法继续消费 ping/pong；
5. 客户端和服务端均配置 20 秒 heartbeat，最终把反压误判成断连。

这是“性能不足触发协议可用性故障”，不只是模型慢。修复方向是让连接控制帧的处理不被
业务队列提交阻塞，或在明确采用 TCP/应用层反压时调整 heartbeat 策略；仅扩大队列会延后
失败并增加延迟，不解决实时因子大于 1 的根因。

## Timeline 使用注意事项

- `profile-start` 必须在负载之前调用，`profile-stop` 在负载完全结束后调用。
- 请求级 trace 只保留已选择请求的原始 span，并有数量上限；高吞吐压测不需要逐请求
  明细时使用 `--no-request-timeline` 降低内存占用。
- 请求仍在执行时，列表页的 `span_count` 可能只统计已关闭 span；查询具体 trace 才会合并
  active span。失败请求应同时检查具体 trace、聚合 profile 和服务日志。
- `#metric` 是数值，不是时间区间。只有名字约定为 `_ms` 时，其原始单位才是毫秒。
- generator 的 `iface_begin→iface_end` 包含 yield 后的发送、lease settlement 和后代完成
  等待。分析工具出现 `Post-output lifecycle waits` 时，应先看 request trace 的事件重叠，
  不要直接优化最后一个业务函数。
- profile 的报告 JSON 包含 t-digest 质心，适合机器合并，不适合直接人工阅读；优先使用
  `timeline.analyze` 输出摘要，并保留原始 JSON 做前后版本对比。
- paced 请求用于判断实时体验，`--no-pace` 只用于吞吐、反压和调度实验，二者结论不能
  混用。
