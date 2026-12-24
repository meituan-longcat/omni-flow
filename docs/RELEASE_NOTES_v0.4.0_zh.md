# Omni-Flow v0.4.0 Release Notes（中文版）

> [English](RELEASE_NOTES_v0.4.0.md) | **中文**  
> **发布日期**：2026-12-23 · **上一公开版本**：v0.3.0（[GitHub](https://github.com/meituan-longcat/omni-flow)）  
> **技术论文**：[arXiv:2606.31093](https://arxiv.org/pdf/2606.31093)  
> **详细技术报告**：[English](TECHNICAL_REPORT_v0.4.0.md) | [中文](TECHNICAL_REPORT_v0.4.0_zh.md)

**Omni-Flow v0.4.0** 面向大规模生产部署完成全面升级。核心运行时整体重构为 **Rust 原生架构**，依托声明式 Control Flow、存算分离 Data Flow、积木式 Compute Flow 与自组网 Redis 元数据服务四层协同设计，**接入新模型像搭积木一样简单，部署集群无需任何外部中心化依赖，像拉起无状态服务一样轻量**。

---

## 核心更新亮点

### 1. 全链路 Rust 化：更低延迟、更高吞吐

- 控制调度、分布式数据面、请求入口与模板分词全面迁入 Rust，累计超过 50 万行原生代码，彻底告别高并发下的 GIL 争抢；Python 只保留模型本身的前向计算逻辑。
- 全链路接近零开销：Control Flow 兼顾通用图编排与微秒级派发；Data Flow 对比原生 SGLang 无额外损耗，在跨机 PD 分离与逐层推送等场景下整体优于原生 SGLang PD。

### 2. Control Flow：动态角色转换、亲和路由与统一异常管理

- **模型零改动实现弹性调度**：多模态流程声明为一张清晰的数据流图，计算角色不写死机器地址和拓扑。无论在线把 Prefill 切换成 Decode，还是按内容、会话或缓存选路，都在控制面直接完成。
- **不停服角色转换与 KV、权重最大复用**：故障重启与在线切换统一执行严格校验，不重启同机内存守护进程、入口和编码器。分布式切分一致时直接复用原 KV 池和全部权重；切分变化时原地回收无主旧 KV 池，并逐参数零拷贝复用分布一致的权重，共卡活跃角色按引用计数安全保留。内置高可用选主、按比例扩缩、Redis 主从故障切换以及 Kubernetes 优先缩容冷缓存节点。
- **长短 Prefill 分流、多并行混布与四维亲和路由**：统一提供内容亲和、会话亲和与过载迁移、系统提示词亲和以及缓存感知加**长短 Prefill 分流**，将短请求和热命中留在短队列、冷长文分流到长队列以保护首字延迟；依托全局 KV 池化，同一集群可自由混布多种不同并行切分的 Prefill 与 Decode 角色。
- **基于 Graph Call 的统一异常管理**：每次多角色请求由单一 Rust `graph call` 托管，任意角色异常、超时或断连时自动联动取消整张请求图，并协同 Data Flow 排空在途 IO、统一释放全部 KV Cache 与 Tmp Buffer 资源，各引擎间无需维护复杂的跨引擎异常感知协议。

### 3. Data Flow 统一数据面：大小页、多向加载与缓存感知

- **逻辑大页管理 + 物理小页存储，原生挂载混合注意力状态**：在“纯 Session 路由”与“完全小页全局匹配”两个极端之间取折中，Omni-Flow 依托内置可扩展 Meta Server，以 8K/16K/32K 逻辑大页统一承载全局目录、驱逐与选路，并将大页快进同步用于**加速全局与本地多级前缀匹配**，目录空间降低 **64×–256×**（千台集群 DeepSeek-V4.1-Flash 按推荐 16K 大页仅需 **`8–21 GB`**）。大页边界原生挂载 SWA / Linear 状态快照及实际 state 位置，实现统一对齐、联合共淘汰与按间隔收敛（单会话间隔内仅保留最新尾态）；不满大页的请求与尾部经内置亲和落入目标 DP 后自动下沉到 64/128 token 物理小页精确命中，零外部路由依赖、零内部碎片。
- **全局池化与多向订阅加载**：
  - **正向逐层预加载 · Prefill → Decode**：Prefill 每算完几层就边算边传，Decode 边收边跑，计算与传输充分重叠；
  - **反向冷层回填 · Decode → Prefill**：多轮对话中，Decode 新生成的 KV 自动异步回写至 Prefill 的内存或 SSD 冷层，加速下一轮 Prefill 且绝不抢占活跃显存；
  - **长短接力回传 · 长 Prefill → 短 Prefill**：长 Prefill 算完超长上下文后可异步回传至短 Prefill 冷层，压低后续短追问的下一轮 TTFT；
  - **四级存储与智能回拉**：打通 **显存 → 主机内存 → 本地 NVMe SSD → 共享冷存** 四级介质，主机内存启动期预映射消除首次换出抖动，本地 NVMe 打包直写卷将 64 层模型收敛到 **2 个文件句柄**，支持多盘条带与 CUDA GDS，并自动处理跨 TP/PP/DP/DCP 切分的零拷贝或重排传输。
- **开箱即用的缓存感知**：直接基于全局大页目录查询 Top-K 命中副本，无需单独维护 KV-Router 服务。

### 4. Session Hold 与 Peer 实时订阅：长期持有 KV，保障双工流式低延迟

- **Session Hold · KV 长期驻留**：面向全双工实时音视频与多轮 Agent，让活跃会话长期持有同一组 KV 物理槽位，**避免双工流式短 Prefill 频繁申请和释放 KV 资源，同时保护会话 KV 不被 LRU 驱逐**；后台攒满完整页异步发布、当前轮零等待，关闭或超时后统一排空，并发打断与重发安全无死锁。
- **对称 Peer 实时订阅**：在 PD 分离部署下，配对的 Prefill 与 Decode 围绕同一会话实时增量同步新算出的 KV 页，走 NVLink 或 RDMA 并自动兼容异构并行切分，显著降低实时交互延迟。

---

## 更多生态与平台升级

- **积木式 Compute Flow**：将编码器、解码器、LLM、Diffusion、Tokenizer 与实时媒体前端沉淀为标准积木，接入新模型只需复用底座并补齐模型前向逻辑。
- **零额外中心化服务**：内置服务发现与自组网 Redis，不依赖 etcd、NATS、独立 KV-Router 或外部缓存集群，部署像无状态服务一样简单。
- **Diffusion 与原生实时语音视频**：统一 Diffusion 运行时与 LLM 共享权重和多级缓存，支持流式视频输出；原生 Rust 实时媒体与 VAD 前端支持随时打断与历史回滚。
- **GPU 与昇腾 NPU 一套代码运行**：统一硬件抽象覆盖 NVIDIA GPU 与昇腾 Ascend 910B NPU，全链路支持多级缓存与 RoCE RDMA。
- **WebUI 与 22 个开源模型示例**：支持桌面和手机浏览器实时查看拓扑、监控 KV 与在线控制角色转换，覆盖 LLM、VL/EPD、ASR、TTS、全双工 Omni、图文视频生成、世界模型与机器人 VLA，完整清单见 [README.md](../README.md#supported-models)。

---

## 从 v0.3.0 升级说明

1. **构建原生组件**：使用 `docker/install.sh` 或 `docker/build_native.sh` 编译 Rust 扩展与内存守护进程，运行环境需安装 `gperftools` 以提供 `tcmalloc`；旧版 Python 控制面已移除。
2. **资源配置升级至 v2**：`resource.yaml` 采用更简洁的声明式格式，仅需声明角色副本数、卡数与共卡层级，详见 [SCHEMA_V2.md](../omni_flow/deploy/launch/SCHEMA_V2.md)。
3. **Redis 配置建议**：多机部署建议开启 `maxmemory-policy noeviction`；超大规模缓存建议开启逻辑大页配置。
