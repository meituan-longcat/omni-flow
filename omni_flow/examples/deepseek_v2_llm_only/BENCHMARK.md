# omni-flow vs SGLang PD 性能对比

对 DeepSeek-V2-Lite 分别用 omni-flow 单机 1P1D 和 sglang 官方 disaggregation 单机 1P1D
两种方式部署,在相同 prompt / 相同并发下扫描 **TTFT** (Time-To-First-Token) 和
**TPOT** (Time-Per-Output-Token, 又叫 ITL).

## 测试目标

对齐硬件、模型、prompt、采样参数,在同一台 2×GPU 机器上比较:
- **TTFT 分布** (avg / p50 / p95): 请求从发出到收到第一个 token 的时间。
- **TPOT 分布** (avg / p50 / p95): 首 token 之后相邻 token 的平均间隔。
- **端到端吞吐** (req/s, output tok/s): 压满带宽后的整体吞吐。
- **调度延迟差**: omni-flow 走 Ray + Redis + MemoryManager 直传,sglang 走 mini_lb + mooncake KV
  transfer,在同并发下延迟差多少。

## 前置条件

- 一台机器,至少 2 张 GPU (cuda:0 = prefill, cuda:1 = decode),NIC 支持 RDMA
  (若 mlx5_7 不可用,`export OMNI_FLOW_IB_DEVICE=<NIC>`)。
- Redis 已启动 (`bash omni_flow/deploy/start_redis.sh`)。
- DeepSeek-V2-Lite 模型已下载,导出 `OMNI_FLOW_MODEL_ROOT`。
- 从 omni-flow 项目根目录执行下述所有命令。

## 目录结构

| 文件 | 用途 |
|------|------|
| `start_omniflow_1p1d.sh` | 拉起 omni-flow 1P1D (薄包装 `start_pd_1node.sh`) |
| `start_sglang_1p1d.sh` | 拉起 sglang prefill server + decode server + mini_lb |
| `benchmark_client.py` | 统一压测客户端,同时支持 omni-flow `/request` 和 sglang `/generate`,流式采集 TTFT/TPOT |
| `run_benchmark_sweep.sh` | 扫描并发 1/2/4/8/16/32,把每档结果落到 `results/` |
| `compare_benchmarks.py` | 读取 `results/*.json`,输出对比 markdown 表 + 双侧曲线 |
| `results/` | 每次跑压测的原始 JSON (含每条 request 的 TTFT/TPOT/tokens) |
| `logs/` | server 端 stdout/stderr |

## 测试方案

### 1. 变量控制

两侧的 sglang `ServerArgs` 已完全对齐 (omni-flow 侧通过
`config.yaml → build_server_args_from_backend_params` 组装, sglang 侧写死在
`start_sglang_1p1d.sh` 的 `COMMON_ARGS` 里):

| 项 | 值 |
|----|----|
| 模型 | DeepSeek-V2-Lite (同一份 ckpt 路径) |
| TP / DP / EP | 1 / 1 / 1 |
| Prompt | 内置 ROUND0+ROUND1 (~700 tok) 中长上下文,固定不变 |
| `max_new_tokens` | 128 (足够统计 TPOT,又不至于跑太久) |
| Sampling | `temperature=0, top_k=1, ignore_eos=true` (完全 greedy,消除随机性带来的 tail 差) |
| `page_size` | 64 |
| `mem_fraction_static` | 0.75 |
| `max_running_requests` | 16 |
| `max_prefill_tokens` | 999999 |
| `chunked_prefill_size` | 512 (sglang decode 侧内部会强制关掉,不影响) |
| `schedule_conservativeness` | 5 |
| `cuda_graph_max_bs` | 16 |
| `attention_backend` | triton |
| `disable_overlap_schedule` | ON |
| `disable_piecewise_cuda_graph` | ON |
| `enable_deterministic_inference` | OFF (两侧一致) |
| `enable_metrics` | ON |
| `load_balance_method` | round_robin |
| `decode_log_interval` | 50 |
| `watchdog_timeout` | 9999999 |
| KV backend | omni-flow: MemoryManager 直传 + mooncake bootstrap; sglang: mooncake + `mlx5_7` |

采样两侧都开 `ignore_eos + max_new_tokens=128`,保证每条 request 生成的 token 数完全一致
—— 否则 sglang 可能早停,TPOT 分母不一致,数据没法对齐。

### 2. 并发扫描

对每个并发点 `C ∈ {1, 2, 4, 8, 16, 32}`:
- 发出 `N = max(50, 4 × C)` 条 request,`concurrency = C`。
- 前 5 条视作 warmup 从统计里剔除。
- 每条 request 用独立 session_id (不复用 prefix cache,避免 prefill 被短路影响 TTFT)。

### 3. 指标定义 (客户端侧统一口径)

- **TTFT** = `t(first data chunk received)` − `t(request sent)`。
- **TPOT** = `(t(last token callback) − t(first token callback)) / (n_tokens − first_batch_tokens)`。首个回调可能合并多个 token，整批不属于可观测的 decode 间隔；必须至少有一个后续 token 且时间窗口为正才计入。
- **per-request decode throughput** = `(n_tokens − first_batch_tokens) / (t(last token callback) − t(first token callback))`，与 TPOT 使用同一时间窗口。
- **端到端** = `t(response done)` − `t(request sent)`。
- **throughput** = `sum(output_tokens) / wall_time_of_that_sweep_point`。

所有时间都在客户端记录,server 端时钟差不影响对齐。

### 4. 跑测流程

```bash
# 环境
export OMNI_FLOW_MODEL_ROOT=DeepSeek-V2-Lite
export OMNI_FLOW_IB_DEVICE=mlx5_7   # 视机器改
export BENCH_DIR=omni_flow/examples/deepseek_v2_llm_only

# 1) 起 omni-flow 1P1D
bash $BENCH_DIR/start_omniflow_1p1d.sh
# 等 "server ready" 后:
bash $BENCH_DIR/run_benchmark_sweep.sh omniflow
# 停
bash $BENCH_DIR/start_omniflow_1p1d.sh --stop

# 2) 起 sglang 1P1D
bash $BENCH_DIR/start_sglang_1p1d.sh
# 等 mini_lb ready:
bash $BENCH_DIR/run_benchmark_sweep.sh sglang
# 停
bash $BENCH_DIR/start_sglang_1p1d.sh --stop

# 3) 对比
python $BENCH_DIR/compare_benchmarks.py results/
```

### 4.1 两机 PD 分离启动 (omni-flow)

单机 2×GPU 不够或想跨机验证 prefill/decode 独立扩展时,用
`start_omniflow_1p1d_2node.sh` 拉两机版本。拓扑:

- **head 机** (`RAY_HEAD_IP`, label `omni_flow.role=prefill`): 跑 prefill_group + entry
  (HTTP 8181)。
- **worker 机** (label `omni_flow.role=decode`): 跑 decode_group。

前置条件在两台机器上都要满足:

- 相同版本的 omni-flow / sglang 代码。
- 相同路径可访问的模型 ckpt。
- 两机之间 RDMA 互通 (mooncake bootstrap + KV 传输依赖),NIC 名字通过
  `OMNI_FLOW_IB_DEVICE` 指定,不同则各自 export。
- head 机上 Redis 已启动 (`bash omni_flow/deploy/start_redis.sh`),worker 通过
  Ray 拿到 Redis 地址,不需要单独起。

启动步骤 (在两台机器上都 `cd` 到 omni-flow 项目根目录):

```bash
# 两台机器共同 export
export OMNI_FLOW_MODEL_ROOT=DeepSeek-V2-Lite
export OMNI_FLOW_IB_DEVICE=mlx5_1          # 各自视机器改
export RAY_HEAD_IP=10.10.10.10            # head 机的 IP, 两机都要 export
export RAY_PORT=6380                       # 可选, 默认 6380
export NUM_GPUS=4                          # 每机 GPU 数, 默认 4
export BENCH_DIR=omni_flow/examples/deepseek_v2_llm_only

# 1) 在 head 机起 Ray head
bash $BENCH_DIR/start_omniflow_1p1d_2node.sh ray-head

# 2) 在 worker 机加入 Ray 集群
bash $BENCH_DIR/start_omniflow_1p1d_2node.sh ray-worker

# 3) 验证两机 Ray 都在
bash $BENCH_DIR/start_omniflow_1p1d_2node.sh status
# 期望看到 head + worker 两个 node, label 分别是 prefill / decode

# 4) 在 head 机拉起 omni-flow (prefill_group + decode_group + entry)
bash $BENCH_DIR/start_omniflow_1p1d_2node.sh start
# 日志: logs/omniflow_1p1d_2node.log
# 等到 entry HTTP 8181 打出 "server ready"

# 5) 在 head 机 (或任何能访问 8181 的机器) 跑压测
bash $BENCH_DIR/run_benchmark_sweep.sh omniflow

# 6) 停止
bash $BENCH_DIR/start_omniflow_1p1d_2node.sh stop            # head 机: 停 omni-flow
bash $BENCH_DIR/start_omniflow_1p1d_2node.sh ray-stop        # 两台都执行, 清理 ray
```

两机版本的常见坑:

- **`RAY_HEAD_IP` 必须两机一致**: worker 用它加入集群,head 侧 `start` 也用它
  拼 `--ray-address`。写错会连不上。
- **NIC 不同**: mlx5 名字两机可能不一样,分别 export `OMNI_FLOW_IB_DEVICE`。
  mooncake bootstrap 用错 NIC 会卡在 KV 传输握手。
- **label 别改**: prefill_group / decode_group 的调度依赖 `omni_flow.role`
  label,`start_ray_cluster.sh` 已经打好,自己起 ray 容易漏。
- **端口** 8181 (entry HTTP) 和 8998 (mooncake bootstrap) 只在 head 机监听,
  worker 侧只要 Ray 6380 通即可。

### 4.2 两机 PD 分离启动 (sglang)

对照组:同样两台机器,同样一份 ckpt,用 sglang 官方 disaggregation 拉起
prefill / decode / mini_lb 三个进程。拓扑:

- **PREFILL_HOST** (机器 A, cuda:0): `sglang.launch_server --disaggregation-mode prefill`
  监听 30000,bootstrap 8998。
- **DECODE_HOST** (机器 B, cuda:0): `sglang.launch_server --disaggregation-mode decode`
  监听 30001。
- **LB_HOST** (默认 = PREFILL_HOST): `sglang_router --mini-lb --pd-disaggregation`
  监听 8188,压测客户端打这个。

前置条件:

- 两机 sglang 版本一致 (与 omni-flow 侧同一份 sglang 依赖)。
- 相同路径可访问模型 ckpt (`MODEL_PATH`,缺省 fallback 到 `OMNI_FLOW_MODEL_ROOT`)。
- 两机 RDMA 互通,`OMNI_FLOW_IB_DEVICE` 分别 export。
- 与 omni-flow 版本 §4.1 **不能同时跑**:双方都会抢 8998 bootstrap 端口。
  先 `bash $BENCH_DIR/start_omniflow_1p1d_2node.sh stop` 再起 sglang。

启动步骤:

```bash
# 两台机器共同 export
export MODEL_PATH=DeepSeek-V2-Lite
export OMNI_FLOW_IB_DEVICE=mlx5_1            # 各自视机器改
export PREFILL_HOST=10.10.10.10           # 机器 A IP, 两机都要 export
export DECODE_HOST=10.10.10.10           # 机器 B IP, 两机都要 export
export LB_HOST=${PREFILL_HOST}               # 默认与 prefill 同机
export BENCH_DIR=omni_flow/examples/deepseek_v2_llm_only

# 1) 机器 A: 起 prefill (前台阻塞, 建议 tmux/screen 或 & 后台跑)
bash $BENCH_DIR/start_sglang_1p1d_2node.sh prefill
# 日志: logs/sglang_prefill.log, pid: logs/pids/prefill.pid

# 2) 机器 B: 起 decode
bash $BENCH_DIR/start_sglang_1p1d_2node.sh decode
# 日志: logs/sglang_decode.log

# 3) 机器 A (LB_HOST): 起 mini_lb
bash $BENCH_DIR/start_sglang_1p1d_2node.sh lb
# 日志: logs/sglang_lb.log, 监听 0.0.0.0:8188
# 等 prefill/decode 都打出 "server is fired up" 再起 lb

# 4) 在任意能访问 LB_HOST:8188 的机器跑压测
bash $BENCH_DIR/run_benchmark_sweep.sh sglang

# 5) 停止 (每台机器分别执行本机的角色)
bash $BENCH_DIR/start_sglang_1p1d_2node.sh --stop prefill      # 机器 A
bash $BENCH_DIR/start_sglang_1p1d_2node.sh --stop lb           # 机器 A
bash $BENCH_DIR/start_sglang_1p1d_2node.sh --stop decode       # 机器 B
# 或本机一键清:
bash $BENCH_DIR/start_sglang_1p1d_2node.sh --stop all
```

sglang 两机版本的常见坑:

- **IP 三处必须写对**: prefill 机 `PREFILL_HOST` = 本机对外 IP、decode 机
  `DECODE_HOST` = 本机对外 IP、lb 机两个都要,mini_lb 用它拼 `--prefill` /
  `--decode` URL。填 localhost / 127.0.0.1 会让对端连不进来。
- **NIC**: `--disaggregation-ib-device` 由 `OMNI_FLOW_IB_DEVICE` 灌,两机不同就
  各自 export。用错 NIC → mooncake fallback TCP → 传 CUDA 显存静默 0 字节。
- **启动顺序**: prefill / decode 都 ready 后再起 mini_lb,否则 router 首个 probe
  会失败,得手动重启 lb。
- **端口冲突**: 8998 bootstrap 和 omni-flow 版共用,不能同时跑。8188 lb 端口若被
  占,`export LB_PORT=<other>` 覆盖,`run_benchmark_sweep.sh` 也要跟着改。
- **`--host 0.0.0.0`**: 已经在脚本里写死,防止只 bind 127.0.0.1 导致跨机连不上。


### 5. 需要看的现象

- **低并发 (C=1,2)**: TTFT 差异 ≈ 两侧调度/传输栈固有开销。这里 omni-flow 的
  Redis / Ray Actor 通路会比 sglang 直连 HTTP 慢多少,一目了然。
- **中并发 (C=8,16)**: TPOT 应稳态,差异反映 decode 侧 batching / cuda graph
  的效率;两侧 `cuda_graph_max_bs=16` 已对齐,还看得到差就是调度器差异。
- **高并发 (C=32)**: 超过 `max_running_requests=16`,进入排队。TTFT 会飙,TPOT 应
  稳态。看两侧排队策略哪边尾延迟更好。

### 6. 常见坑

- **session_id 复用**: omni-flow 同 session 会命中 prefix cache,TTFT 会假性变好。
  `benchmark_client.py` 每条 request 用 `uuid4` 做 session_id,保证 miss。
- **max_new_tokens 不一致**: 见 §1,必须 `ignore_eos=true`。
- **热身不足**: cuda graph 首几条 request 会触发 capture,TTFT 尖峰,必须扔掉前 5 条。
- **NIC 不同**: 两侧都写 `mlx5_7`,若跨机变了,分别 export 覆盖。
- **端口占用**: omni-flow 用 8181, sglang mini_lb 用 8188, prefill 30000, decode 30001,
  bootstrap 8998。跑之前 `lsof -i :端口` 检查。
