# Rust 空图优化对照

冻结基座为 `d81da8fb`，SGLang 子模块 `941803bf`。客户端和 parser/generate
都是 Rust；C128、256次有效输出，每次独立启动 warmup128、正式512请求，
三组交错 A/B，每侧1536正式请求。关闭 Timeline/Request Trace，ACK窗口保持1。
这是无模型、无真实MM/KV的控制流负载，不代表真实SGLang或模型性能。

## 解码表示与 reducer 锁分区

MessagePack 使用上游借用解析器，最后仍返回拥有所有权的JSON；结构错误回退原解析器，
保留错误措辞和优先级。局部正常帧快5–13%，非法类型快约17%，截断帧慢约34%。
三组端到端 TPOT5.181→5.146ms，TTFT27.205→26.742ms，但TTFT P95回退。
这项收益较小，不能将截断错误路径描述为无性能代价。

原先所有请求共享同一节点的 reducer 锁。分区在同一节点状态所有者内部完成：
16个固定分区共享不可变编译计划，coordinator绑定时按完整RequestKey缓存分区。
同一请求及后续同key调用始终进入同一分区，碰撞继续安全串行；不按模型或测试身份选择算法。
关闭、诊断与snapshot遍历全部分区，失败discard后的状态继续由节点保留。
取消、资源释放和物理排空不变；没有增加线程、业务容量或新生命周期权威。

局部实际 `coordinator.receive/complete`，128请求、每请求128个变化输入，四轮交错：
单线程8.169→7.974µs，4线程9.357→2.823µs，约3.31倍吞吐。启动时增加15个空reducer/节点，
不复制编译计划。该改变适用于共享engine的本地/远端调用方；真实模型与复杂布局另行验收。

以下对照基线已包含借用解码器：

| 指标 | 单锁 | 16分区 |
|---|---:|---:|
| TTFT均值/P95（ms） | 26.673 / 48.942 | 28.043 / 68.381 |
| TPOT均值/P95（ms） | 5.257 / 5.459 | 3.756 / 3.950 |
| E2E均值（ms） | 1393.569 | 1009.499 |
| 吞吐（请求/s） | 90.60 | 124.11 |
| Entry CPU（µs/输出） | 254.99 | 261.01 |
| worker CPU（µs/输出） | 161.99 | 157.69 |

TPOT三组均改善，TTFT尾部回退。按用户接受TPOT收益的取舍保留，不能宣称首输出优化。
CPU计数包含warmup。分区前后的暂停线程采样只用于发现竞争，不用来估算耗时占比。

## 分配器诊断

在同一分区native上，仅两个服务角色预加载系统tcmalloc，driver/Rust client不变。
库为 `libtcmalloc_minimal.so.4.5.10`，SHA256：
`7987fed4ef51a8eb55801d842f9490050d15fe0b37d347d3624ce153eb8b1581`。
记录每个角色的LD_PRELOAD和实际进程映射；三组均改善：

| 指标 | libc | tcmalloc |
|---|---:|---:|
| TTFT均值/P95（ms） | 26.416 / 66.225 | 12.520 / 21.655 |
| TPOT均值/P95（ms） | 3.740 / 3.954 | 2.471 / 2.575 |
| E2E均值（ms） | 1003.817 | 651.855 |
| 吞吐（请求/s） | 124.80 | 194.29 |
| Entry CPU（µs/输出） | 258.53 | 176.83 |
| worker CPU（µs/输出） | 156.98 | 86.32 |

C1×256、warmup8/正式32单对：TTFT3.064→2.892ms，TPOT0.2448→0.1864ms。
单对只作串行标定，不能认证尾部非劣。该实验隔离的是进程级分配策略，尚未统计每阶段
allocation数量，也不把全部差值归为malloc锁等待。分配器影响角色进程中的Rust/C/Python，
内存高水位、长稳、真实MM/CUDA和模型性能尚未由这轮实验验收，因此保持显式选择，默认不变。
与锁分区是两组独立对照，不把局部比例相加。10ms TTFT / 2ms TPOT目标仍未达到。

复现命令和输出契约见 [空图流程](../../benchmark/control_flow/README.md#c128-rust-空图流程)。
分配器通过 `--role-allocator-library /absolute/path/to/library.so` 选择；对照时不传该参数。
交错启动并从原始样本合并分位数；不要同时构建或跑其他负载。

## 验证范围与原始证据

401项Rust核心测试通过，11项ignored。17个Rust集成套件150通过、2失败、1ignored；
两个graph_compiler失败在恢复全部分区生产代码的同基线上完全一致，均为Bagel冻结fixture
缺少 `abc_occurrence_anchor:null`，没有修改fixture。原有RPC progress observer偶发超时仍登记，
不能写成所有CI已全绿。分区覆盖独立请求并发、direct/顺序SLB/parallel、乱序、失败discard
保留、取消后真实worker完成、清理和snapshot一致性；真实模型质量/性能不由这些用例替代。

本地原始制品 `artifacts/borrowed-msgpack-20261120/`、`artifacts/task-wake-20261120/`、
`artifacts/request-runtime-20261120/` 不随Git提供。保留源码、构建目标/features、依赖、native/client
哈希、原始逐请求时间戳、库映射、失败日志和清理回执。分区native SHA256为
`d008882df209b04df07b2dd34db995033feecb151de5e7868c5fb769c8d2b5d4`，
其基线借用解码native为 `9d386a54df5c4f38d8a34b952fe29a4a128a053de831d7303366ba38980379b6`。
诊断Task/RPC探针和context-owned草稿未进入生产代码。

## 发布版本与未关闭项

提交前已同步到 `d42cb7c5`，没有覆盖远端 KV 发布/回收修复。重新从同一路径构建
纯基线和候选，匹配 MM SDK/daemon 与 Qwen 输入扩展；候选通过401项核心测试
（11 ignored）和265项原生 Python 边界回归。候选 Control native SHA256：
`c3b680364d49de5d3ac6304f5955ff512612c61b757e22ff5097c2bf4590c2d1`。
这些检查不代替同步版本的端到端与真实模型验收，上文性能数字仍仅属于 `d81da8fb`。

`d81da8fb` 候选的 DeepSeek 原 release deterministic_accuracy suite 通过：GSM8K128
得分0.328125，MMLU128得分0.25，阻断性能门禁通过；原 nonblocking mixed-batch
duration 相对历史参考回退，仍需同源基线归因。Qwen combined_perf 先后因 GPU
退出回收未完成和遗漏输入原生扩展而未完成推理，不能记录为模型通过。环境已补齐，
同步到 `d42cb7c5` 后的 DeepSeek/Qwen 复验仍待完成。原始失败和未完成范围保留在
本地 `artifacts/review-runtime-20261120/`，不随 Git 提供。

用户明确要求先 commit/push，再在 `feature/ci-regression-followup-20261117` 继续开发；
本次按该顺序交付，不宣称最终模型 CI 全绿。随后进行所有 Rust 构件默认 tcmalloc
的独立修改与验收，本提交仅包含显式 benchmark 分配器选项。已发布的本轮提交
`f11e55a2`、`d81da8fb` 都已在指定远端分支；隔离开发分支没有额外遗漏的已提交改动。

## 公共依赖与 Rust 默认 CPU 分配器

后续按用户要求统一在 `feature/ci-regression-followup-20261117` 开发。39项公共 Rust 依赖的
版本/路径归入根 `workspace.dependencies`；46个显式 workspace 成员复用这些声明，各自保留
feature、optional 和 default-features。280个解析包及其 feature 集合与整理前一致，Cargo.lock
没有升级包版本。text codec 单独构建时也无条件链接共享 allocator，仅 sentencepiece 才启用 IO。

`native_runtime/src/allocator.rs` 为所有依赖方提供默认 Rust CPU 堆：直接调用动态
`libtcmalloc_minimal` 的 tc_malloc/calloc/memalign/realloc/free，而非依赖 LD_PRELOAD。
独立 client、MM daemon、Control/Data/Compute 与业务扩展共用此策略；显存、MM 资源池预算、
发布回执和 IO fence 不变。shared runtime 的 pkg-config 探测集中处理系统依赖；部署 wheel 使用
Linux tag 并跳过私有库打包，Docker 增加 gperftools 开发/运行库。其他平台及完整镜像未验收。

冻结 A/B 以 `475054f7` 为基线；SGLang `941803bf`。同一份已发布 Rust parser/generate/client
流程，C128×256、warmup128/正式512，三组独立交错启动，每侧1536正式请求。没有预加载
分配器，保留同一文件系统预加载库；关闭探针，每个候选角色均映射同一份系统 tcmalloc，
SHA256 `7987fed4ef51a8eb55801d842f9490050d15fe0b37d347d3624ce153eb8b1581`。

| 指标 | 原 System 默认值 | Rust 默认 tcmalloc |
|---|---:|---:|
| TTFT均值/P95（ms） | 27.023 / 66.817 | 12.405 / 20.727 |
| TPOT均值/P95（ms） | 3.796 / 4.005 | 2.410 / 2.481 |
| E2E均值（ms） | 1017.949 | 636.064 |
| 吞吐（请求/s） | 123.11 | 199.36 |
| Entry CPU（µs/输出） | 260.98 | 175.48 |
| worker CPU（µs/输出） | 158.86 | 85.26 |

各轮TPOT为3.802/3.860/3.726 → 2.415/2.397/2.419ms；Entry/worker局部CPU每输出
下降约33%/46%，三轮均改善，不将全部收益归为 malloc 锁等待。10ms/2ms仍未达到。
基线/候选 Control native SHA256：
`c3b680364d49de5d3ac6304f5955ff512612c61b757e22ff5097c2bf4590c2d1` /
`5f3d257f76e554f6f9387d6221fb837edbf31d90030a062cf5d8bd3a08c1f91e`。
本地原件 `artifacts/allocator-default-20261120/` 不随Git提供，保存原始分布、库映射、源码、
依赖图、完整命令和native/daemon/client哈希。`source-ab.patch`/`manifest-ab.json` 对应测量时
源码；随后只给空图身份比较增加实际 allocator 库指纹，不改变已测 Rust 执行路径。

验证：allocator实现阶段401核心、103运行时通过；最终统一依赖产物265原生边界回归通过，
构建策略12项通过，实际Linux wheel构建/解包/导入通过且未私带tcmalloc。8个扩展/工具产物
确认动态链接，覆盖CPU对齐、zeroed、扩缩容、跨线程释放和真实Rust堆归属。原手动身份clone
探针观察实际tcmalloc，100000次clone仍为0分配。构建测试原有examples/all计数过期和遗漏
workspace成员在同源基线复现，按真实12/15项路由及明确成员修正，未改性能或质量门限。

原release DeepSeek同源基线已通过：GSM8K128为0.3203125、MMLU128为0.234375；
nonblocking mixed-batch duration为132752.5ms，相对旧参考81505.8ms回退在System基线就存在。
用户随后明确要求“不用跑模型ci了，先review+push代码吧”：已停止候选DeepSeek并完成资源清理，
该候选pipeline因中断/无benchmark结果记录为failed，不能描述为模型通过；Qwen未启动。
本次按此明确发布顺序交付。真实模型性能、内存高水位、长稳、其他backend/平台仍未验收。
发布前同步 `efdeac2e`，该远端增量只改Cosmos CI fixture，无原生代码/依赖差异；没有覆盖他人提交。

## Tensor/page identity 与 master 整合复验

目标分支 `feature/ci-regression-followup-20261117`，原远端 `9e5f0f6b`。
`master` 的 `8756a3b5` 已 squash 合入至 `6156256a`，两者文件树相同；
从该边界重放 15 项提交到 `119c5c54`，保留 master 新增构件、线程配置及远端两项修复，
然后整合本地 Tensor/page、aligned group 和 KV 压测修改。SGLang 保持 `941803bf`。

共享数值输出走原 MM Tmp producer 与版本化字节 ABI；input/hash Tensor 留在 Compute，
KV MM 请求只传 page IDs。history 的逻辑输入以 page identities 和摘要声明未来内容，
完成后仍校验实际复制值与原始 IO fence。完整注册 aligned layout 才能复用组读 guards；
所有其他布局保留普通 acquire，未按模型、角色或压测身份选择生产算法。

review 补齐取消后借出 reader 的组配额寿命、并发缓存 winner 的 Ready 校验、
重复页计费/异构列回退及投影边界验证；没有提高默认引用、物理内存或并发预算。
另捕获旧 publication ACK 晚于新 history snapshot 的竞争：只让覆盖当前 history 的
ACK 推进 cursor，其他 ACK 继续原校验、缓存与退休。确定性交错真实 MM 用例修前失败、
修后严格/宽松两种元数据均通过，daemon 的 generation/coverage 检查未放宽。

局部对照使用同一最终测试二进制与原 request-held guards，25920 个已有成员视图、
6 轮交错、每轮 8 次。旧映射/安装准备中位 20.887ms，直接组投影 5.8845ms，
下降 71.83%；包含正确的借出配额保留。这是局部收益，不是整体相对 master 的收益。

最终配套 native/SDK/daemon 的单轮复验，均 C128、warmup128/正式512、256次输出，
关闭详细探针，保留逐输出 ACK：

| 负载 | TTFT 均值/P95 ms | TPOT 均值/P95 ms | E2E 均值 ms | 请求/s |
| --- | ---: | ---: | ---: | ---: |
| Rust 空图 | 13.178 / 22.683 | 2.502 / 2.600 | 660.684 | 191.98 |
| Tensor + 真实 KV | 2496.557 / 3415.604 | 0.225 / 0.248 | 2641.402 | 44.52 |

KV 负载读取 checkpoint 的 27 层、576 bf16 MLA 几何；65536 输入、61440 真实命中、
page64、10000 GPU 页，CPU/SSD KV tier 关闭，不加载权重/执行 forward。每请求验证
960 读页和68私有页。平均 capture100.89ms、match189.93ms、allocate1980.37ms、
prepare2271.20ms、release9.86ms；prepare 在 TTFT 内，不能重复相加。

KV 输出活跃峰值6、时间加权2.52；空图为128/116.49（含 warmup）。因此 KV 的0.225ms
TPOT不能认证128条同时输出，更不能据此宣称达成2ms目标。空图10ms/2ms仍未达。
前一未整合 R4 单轮 KV TTFT2342.58ms，本轮2496.56ms，约高6.6%；没有因局部收益
把端到端回退写成改善。这些是独立复验，不是新的交错 A/B 或模型性能验收。
后续重点仍是 allocation 的 CPU 准备/排队与宽 component plan 展开。

最终通过：Data Flow核心1200（77 ignored）、Control核心401、LLM引擎224、
native runtime103、Redis SDK7、真实MM sequence33、9组Control传输96、
原生Python边界454/140子测试（15 skip），以及原间歇失败32轮和启动绑定补验3项。
构建/线程配置29项通过；真实MM dense17/256字段（显式owner容量512）准确并排空，
原容量128拒绝256字段的负例保留。未改变实际部署容量。
用户要求不跑模型推理 CI；未验完整模型、跨机、GPU COW全矩阵及长稳，不宣称全仓CI通过。

原始首次失败、配套修复前后证据、源码/native/daemon哈希、逐请求时间戳、健康与清理回执
位于本地 `artifacts/rebase-master-review-20261123/`，不随Git上传。
另有一次诊断误加载其他工作区pytest配置而SIGSEGV，已标为无效证据；
`test_callback_batch.py` 收集时引用 master 已不存在的接口，源码/测试与master一致，
保留原失败，未删断言或恢复旧接口，该未受影响的历史测试未计入454项。


## 不可变分配计划和容量需求复用

基座为 `f42b9743`。共享实现位于 `global_param/session_allocation.rs`、
`requests/allocation.rs` 和 `transfers/scheduler/requests.rs`：worker/IO交接共享不可变计划，
同一提交只构造一次容量footprint。普通KV、checkpoint/workspace的原始allocation group和
绑定SessionResources的sequence allocation均自动复用；不按模型、角色或请求身份切换。
原始申请仍首次验证全部页；绑定快照的footprint还包含其所有源页。每次准入和执行仍读取
当前容量，保留源页检查、canonical scope/store、replay内容、取消、COW与真实完成fence。
缓存的是需求，未缓存可用容量或物理完成。已完成分配记录只保留计划，不延长匹配快照生命周期。

真实Host页和SessionResources上的六轮交错局部复现，测量计划交接与两次容量检查；
普通申请计入首次footprint构造，尚未包含RPC、源页获取或物理分配：

| 分支×读页 | 原路径中位（ms） | 普通申请复用后（ms） |
|---|---:|---:|
| 2×128 | 0.100911 | 0.050908 |
| 8×256 | 1.039069 | 0.523447 |
| 27×960 | 12.286093 | 6.233249 |

约49%的局部减少不能外推为TTFT同比减少。仅优化绑定快照路径不足以覆盖普通KV的
`submit_allocation_groups`；最终缓存放在两类提交共用的不可变描述中。

原零等待负载保留：冻结版不重跑，最终候选独立启动三次，正式1536条，C128/256输出，
输入65536、实际命中61440、page64、27层/10000 GPU slots，CPU/SSD KV tier关闭。
正常态关闭探针，ACK窗口1；这是同机真实MM/KV申请、无权重和数值forward的负载。

| 指标 | 原冻结版（512条） | 候选（1536条） |
|---|---:|---:|
| TTFT平均 / P95（ms） | 2496.557 / 3415.604 | 2255.171 / 3179.662 |
| allocate平均 / P95（ms） | 1980.373 / 2385.582 | 1695.658 / 2082.930 |
| release平均 / P95（ms） | 9.860 / 28.342 | 12.206 / 38.777 |
| TPOT平均（ms） | 0.224843 | 0.227844 |
| E2E平均（ms） | 2641.402 | 2423.693 |
| 请求/s | 44.524 | 48.994 |

观察到TTFT约低9.7%，不是新交错A/B认证。release有所变慢，不能只报告allocate收益。
该零等待候选的输出窗口峰值8、正式窗口时间加权重叠2.99，不能把0.228ms称为C128流式验收。
空图零等待单轮TTFT12.548ms、TPOT2.454ms；此路径不使用新分配描述，不归因该变化。

单独的512条诊断中，分配任务创建至worker启动平均1648.991/P952058.792ms，
本地reads准备21.281/26.642ms，reserve1.315/1.893ms，commit1.282/2.158ms；
提交RPC仍为538080 bytes。创建至启动、RPC、worker内阶段彼此包含，不能累加为额外延迟。
reads仍展开约25920条临时PageRef并投影reader，运行在原生IO Future内，窗口包含本地构造、
锁与线程调度，尚未独立标定纯CPU。剩余重点是宽计划表示与CPU/IO推进位置，不能归因GPU
kernel或仅增加池大小。此诊断属于零等待负载，未作为下文10ms负载的阶段分布。

Data核心1201通过/78忽略，原生集成454通过/15跳过/140子测试通过；覆盖原始/绑定快照、
并发初始化、实时容量变化、重复页、非法计划、Host/File、COW、重试、replay、取消及最后借用者。
按用户要求不跑模型推理CI；跨机、GPU COW全布局和长稳未验收。
本地原始源码/native清单、正常态、诊断和中间候选在
`artifacts/immutable-allocation-20261123/`（最终为`raw-cache/`），不随Git提供。

## 每次decode等待10ms的新合成基线

按用户要求改变合成业务负载：默认脚本每次decode先用共享Rust异步定时器等待10ms，
再依次输出token ID 1～256，包含首token等待。客户端仍是Rust闭环C128，单帧ACK窗口1，
没有客户端sleep、额外抖动或并行预生成。Entry本地、远端、HTTP-only和KV模式均读取同一
`decode_delay_ms`配置；普通生产构建不注册benchmark实现。零等待模式通过
`--decode-delay-ms 0 --stream-start 0`保留，历史制品不覆盖。不同delay不能合并统计。

空图和KV图各三次独立启动、每次warmup128/正式512，共3072条正式请求；3840条总请求的
983040个输出、顺序、EOF、真实命中/申请几何、清理以及已检查的全局引用/私有页/隔离计数归零校验通过。
KV使用相同65536/61440/page64/27层GPU联合池，CPU/SSD KV tier关闭。结果如下：

| 负载 | TTFT平均 / P95（ms） | TPOT平均 / P95（ms） | TTFT减10ms平均 | TPOT减10ms平均 | 请求/s |
|---|---:|---:|---:|---:|---:|
| 空图 | 20.021 / 27.324 | 11.516 / 11.608 | 10.021 | 1.516 | 43.013 |
| KV申请 | 690.526 / 2351.628 | 11.572 / 11.690 | 680.526 | 1.572 | 31.549 |

残差包含定时器误差、调度、传输及背压，不能称为独占框架CPU时间；原始指标完整保留。
平均等待外TPOT在2ms以内，空图TTFT残差仍约10ms且P95为17.324ms，不宣称所有10/2ms目标通过。
客户端观测输出窗口：空图峰值128、正式时间加权重叠126.50；KV峰值128、重叠96.22，
后者不再是零等待时平均仅约3条流的场景。

空图客户端每1ms输出数从零等待的平均47.82/P9559/峰值109，变为三轮平均10.86～10.92、
P9535、峰值53～56；与负载碰撞减轻一致，但它是含网络与消费调度的到达统计，不是锁竞争测量。
Entry进程平均约6.53核降至1.88～1.91核，worker约3.16核降至1.09～1.11核。
每输出CPU并未同比减少：Entry约176→185～187µs，worker约85→106～109µs，包含新增timer开销。
因此不能把新负载相对旧负载的延迟下降当作代码优化收益。

新负载KV capture/match/allocate平均79.486/159.262/312.714ms，prepare合计551.462ms，
release7.365ms。保留全部1536条官方汇总；按开始时间单独分层，初始128条突发共384条的
TTFT平均1815.238ms，后续384条闭环共1152条平均315.621ms。KV准备仍是首输出大项，
后续请求也未达到10ms；新负载下尚未独立拆开其执行、锁和排队占比。

Rust行为测试4项（新增3项）、Python负载/分析/控制器测试27项通过，六次C128正常态通过。
另有C1、6个输出的Entry本地和HTTP-only真实原生链路校验通过。
实现共用Stream循环，等待后再次检查取消，输出失败不再开始下次decode，KV释放仍统一收束。
不是真实SGLang forward、模型精度或GPU kernel性能验收。
本地源码补丁、native哈希、客户端全部逐帧时间戳、每轮结果、CPU/窗口统计与复现脚本位于
`artifacts/decode-wait-baseline-20261123/`，不随Git上传。

## 借用分配元数据与隔离IO就绪线程

基于`e4a40821`，沿用上一节10ms decode负载和冻结的三轮正常态对照，不复跑旧baseline。
候选空图/KV各三次独立启动，每次warmup128/正式512，C128、输出1～256、ACK窗口1。
65536输入/61440命中/page64/27层联合GPU池、10000槽列及CPU/SSD KV tier关闭均不变。
每请求960读页和68私有页，128请求需要9664槽列，小于池容量；本轮不是扩显存或放宽准入。

通用前提是申请计划不可变、已有request组读持有真实Ready guards。`global_param/requests`直接借用
计划中的identity/key做有序投影，省去每请求约25920份临时PageRef及副本键复制；不适用或部分缺失时
仍构造原记录并走canonical获取。完整store/key/content、配额、源页大小、实时容量和取消校验保留。
原先整个prepare Future在两个IO readiness workers上运行，包含CPU元数据阶段；现在通过共享
`native_runtime::task::submit_owned`在既有continuation workers推进，真正IO继续原生await。
原任务独立持有物理完成责任，观察Future取消不丢弃COW。没有新增executor、线程数或资源状态权威。
执行位置适用于raw/SessionResources绑定的全部普通、KV/history、workspace申请；借用投影适用于
满足原aligned组读契约的调用方，不按模型、层数或request身份选择。

真实Host池、真实Ready读视图的六轮交错局部对照（每轮16次，含构造/析构；不含RPC/物理申请）：

| 布局 | 原owned输入投影中位ms | 借用输入投影中位ms | 减少 |
|---|---:|---:|---:|
| 2×128 | 0.092 | 0.065 | 29.40% |
| 8×256 | 0.743 | 0.491 | 33.94% |
| 27×960 | 9.446 | 6.103 | 35.39% |

独立重编前的一组交错复现为27×960的9.712→6.349ms，减少34.63%。
另用两份真实27×960投影占用运行线程，12轮交错的IO就绪探测平均7.318→0.013ms，
中位7.253→0.012ms；只证明该CPU阶段不再阻塞IO readiness，不是申请总耗时的降幅。

关闭详细诊断的正常态结果（每个负载各1536正式请求）：

| 指标 | 原平均 / P95 ms | 候选平均 / P95 ms |
|---|---:|---:|
| 空图TTFT | 20.021 / 27.324 | 20.314 / 26.877 |
| 空图TPOT | 11.516 / 11.608 | 11.533 / 11.626 |
| KV TTFT | 690.526 / 2351.628 | 605.966 / 2019.368 |
| KV TPOT | 11.572 / 11.690 | 11.565 / 11.651 |
| KV capture | 79.486 / 369.926 | 71.130 / 353.133 |
| KV match | 159.262 / 502.274 | 155.805 / 497.352 |
| KV allocate | 312.714 / 912.191 | 242.401 / 788.615 |
| KV prepare总计 | 551.462 / 1723.664 | 469.337 / 1464.074 |
| KV release | 7.365 / 22.881 | 8.080 / 22.351 |
| KV EOF | 3672.556 / 5384.716 | 3577.325 / 5082.869 |

TTFT平均减少12.25%，allocate减少22.48%，prepare减少14.89%；吞吐31.549→32.547请求/s。
空图吞吐43.013→42.996请求/s，不宣称空图收益。候选正式输出窗口峰值均128，时间加权重叠
空图126.65、KV99.19（原126.50、96.22）。KV扣配置等待后的TTFT595.966ms、TPOT1.565ms；
残差仍含timer、调度、传输及背压，不是独占框架CPU。TTFT远未达到10ms。
单流gap共391680个：P95为12.456ms、P99为13.187ms，最大16.810→18.103ms；
不能用平均TPOT残差低于2ms宣称所有gap达标。

保留全部请求汇总，也保留到达分层的变化：每轮正式前128条突发共384样本，TTFT平均/P95
1815.238/2581.774→1606.540/2126.805ms；后续384条闭环共1152样本，平均315.621→272.442ms，
但P95802.906→876.319ms，prepare P95591.014→615.263ms。release平均增加0.715ms。
闭环的后续到达受前序完成影响，不能把这些长尾变化隐藏或宣称每个子集都改善。

修前/修后各独立512正式请求的详细诊断，与正常态分开，未启用完整Timeline：

| 诊断窗口 | 原平均 / P95 ms | 候选平均 / P95 ms |
|---|---:|---:|
| allocation任务创建→实际启动 | 199.534 / 814.804 | 128.045 / 631.031 |
| 实际准备中的reads窗口 | 20.675 / 28.458 | 10.317 / 13.381 |
| 联合槽位reserve窗口 | 1.207 / 1.605 | 1.178 / 1.644 |
| commit窗口 | 1.297 / 2.135 | 1.240 / 2.119 |
| 提交RPC总窗口 | 58.718 / 110.002 | 54.531 / 80.323 |
| SDK提交后等待 | 242.907 / 841.838 | 155.582 / 658.460 |

这些窗口有嵌套，不能相加，也不能把wall残差全归因锁或独占CPU。提交消息仍538080 bytes/request，
SDK submit含本地准备约59.927ms；排队、逐层元数据、匹配和消息表示仍是后续重点。
reserve约1ms，不能把当前数百毫秒的申请窗口称为GPU malloc慢。诊断TTFT为700.241→570.021ms，
不混入正常态605.966ms验收或外推为零等待负载结果。

最终Data核心1201通过/80忽略，runtime相关全feature134通过/6忽略、无默认feature39通过；
配套daemon/Control/Data及输入辅助native重编后，原生集成455通过/15跳过/140子测试通过，
额外显式双GPU KV脚本29项通过。覆盖Host/File、不同宽度/布局、缺失回退、重复视图、部分释放、
取消观察、COW完成、producer隔离、并发申请和释放。3840条正常态总请求的983040个token值、
顺序、EOF及原有全局引用/私有页/隔离计数归零校验全部通过。
按用户要求不跑模型推理CI，不外推跨机、完整GPU COW布局、冷路径性能或长稳。
源码补丁、native清单、局部复现、完整逐请求数据、分层及诊断保存在本地
`artifacts/kv-borrowed-projection-20261123/`，不随Git上传；复现沿用上一节命令和未更改负载。


## 共享所有权、KV 与增量 history 候选（2026-11-24 review）

整合基座为 `5f1006a5`，保留远端 native framework/example bundle 分离；SGLang 为
`941803bf`。本批包含 native graph owner/control generation、原请求物理完成回执、
同请求 input alias 的 Host read grant 复用、全局池映射所有者、紧凑组读/源模板、
前缀 Notice 构造、真实 GPU staging 分块、活跃调度索引与 FIFO 容量提示。
全部依据共享布局、所有权与协议契约生效，不按模型/角色名或压测身份选择算法。
取消标记仍走原 Redis 访问；线程池默认容量未修改；失败的 projection 缓存候选未纳入。

同 owner/generation 只标识原生命周期，不能替代 canonical binding、Ready 检查或物理 IO
fence。input alias 保留真实 MM alias 事务与新 binding；资源关闭等待所有共享 view。
FIFO 提示仅影响选择，真实原子 reserve 仍是容量权威；原 job partition 变化后重新采样，
不能将失效提示缓存成容量不足。GPU 分块有界且等待所有已提交 lane，Unknown 仍隔离保留。
跨库采用既有版本化 service ABI，不传 Rust trait object。

此前冻结版本的局部收益包括 Notice 构造 C8 CPU 8.385→1.696ms、物理排空状态观察
12.389→0.226µs、HandlerSet 快照 CPU 约277.6→173.1ns。FIFO C128局部 wall
60.241→46.926ms，但 CPU104.630→109.907ms，计时不包含 Job 构造，不能宣称所有成本下降。
紧凑 ReadRef 的公开冷 getter 物化曾回退约18%～47%，保留这个代价。
这些不是最终组合的端到端因果分解，也不能相加推算 TTFT。

此前三个独立候选、正常探针关闭的结果如下；不是同一最终二进制的横向验收：

|负载|正式请求/独立启动|平均TTFT ms|P95 ms|平均TPOT ms|错误|
|---|---:|---:|---:|---:|---:|
|空图 HandlerSet 候选|1536/3|20.587|29.187|10.256|0|
|KV Notice 候选|1536/3|271.478|835.457|10.275|0|
|KV+history FIFO 候选|512/1|1308.758|1531.186|122.894|0|

全部保持decode10ms、ID1～256、C128；KV为64K输入/60K命中/page64，history为独立
4K prompt增量+256 decode。空图额外5ms、KV100ms、history+KV150ms的目标均未达到。
KV初始突发改善但持续请求长尾并未一致改善；history较此前组合TTFT增加，TPOT下降，
不同组合和启动次数不足以作严格单变量因果结论。模型推理CI按用户要求未运行。

诊断仅用于定位：MM NativeReady 标记位于重新取得调度锁后，不是硬件完成时间；
request/operation数值不含完整owner，跨owner匹配不得当作唯一因果链。
有限reservoir偏向后续decode，不能用其均值解释首输出；CPU采样覆盖不完整，
不将叶样本比例宣称为精确CPU占比。曾出现CUDA子测试30s超时，原失败日志保留，
后续通过不能自动将其称为已归因的偶发失败。

可复现入口为 `run_empty.sh`、`run_kv.sh`、`run_kv_history.sh`。
详细负载与读回验证见示例README。历史制品位于共享工作区
`omni-flow3/artifacts/perf-three-targets-20261123/`；本轮整合验证位于
`omni-flow3/artifacts/review-push-20261124/`，原始大体积制品不随Git提交。


pull后的同一整合版本、本机串行、探针关闭的单轮回归：

|负载|正式请求|平均TTFT ms|P95 TTFT ms|平均TPOT ms|错误|
|---|---:|---:|---:|---:|---:|
|空图|512|20.176|28.270|10.256|0|
|KV|512|260.985|809.988|10.271|0|
|KV+history|512|1266.287|1512.444|144.199|0|

各含warmup128、正式512，输出与请求排空、actor清理检查通过。history含warmup的640请求
合计11,519,918,080源字节、3840发布回执。它是最终整合可用性回归；仅一次独立启动，
且此前history候选在另一主机运行，不能据此宣称相对它的性能改善或无退化。
正常history TPOT144.199ms，仍远高于10ms注入等待；下一轮从该实际版本继续归因。
本轮详细门禁和已修复的指纹路径失败见 `.agents/plans/ci-status.md`。


## 2026-11-26：B 分支 Control Flow 局部优化整理

基座 `c1755dfea3cc9c2eed5e2e7d5e8ed50b251addd6`，SGLang
`279375de7e524af716a4e04be33d012212d9745f`。全部实现位于共享 Control Flow，
不修改模型、请求语义、容量、线程数、精度、CI 门限或基线，无模型身份开关。

| 优化 | 通用契约与范围 | 已有局部证据 |
| --- | --- | --- |
| HTTP 收尾 | 无 chat/transcription formatter 且不延后 headers 时，省去空 CPU 任务；仍先发送终态并等待原 graph 物理排空 | C128 终态到 EOF 平均约 198→18 µs（零等待） |
| 请求内路由索引 | 所有 route flight 按完整 RequestKey 分组，保留 node/scope singleflight、失败重试的 Arc 身份校验和请求清理 | 1024 个在途请求时 peers 13.168→0.345 µs、清理 7.482→0.621 µs |
| Work 目的地解析 | 严格四字段结构，尾部继续完整 Value 校验；相邻重复地址只做一次 Endpoint 解析；合法批次全部校验后登记 | 新 B 上 256 条单目的地登记 116.393→99.820 µs，8 目的地 230.268→208.658 µs |
| WorkLedger 状态合并 | Open/ClosedBeforeOpen/Settled 与原 opened/closed 集合等价，保留 pending/unknown 索引、原子容量拒绝和幂等重放 | 256 条同批开关 230.64→185.46 µs，先关闭后打开 148.63→93.32 µs；纯打开与重放无明显收益 |
| owned Work 派发 | 只转移无外层 work_id、非终态 Work 的拥有权；终态与 reader fence 保持原路径，借用派发保留原回调事件 | 256/1024 条身份派发约减少 13.7%/16.7% |
| 短列表校验 | 所有非空检查仍先完成，最多 4 项直接比较，其余保留 HashSet | opened 1 项合法校验 94.32→12.33 ns；大批次收益很小 |

上述数据来自各自冻结版本的交错局部实验，不能相加；除明确注明新 B 的解析数字外，
其他局部数据基于 `8054d860`，不作为新 B 的最终组合量化收益。
路由的单请求 peers/目的地查询曾增加约 0.02–0.03 µs，收益主要来自多请求布局。
部分 10ms 负载轮次首输出与 P95 有回退，未宣称首输出得到一致改善。

新 B 上最后一项解析优化的对照为每侧 4 次独立启动、2048 个正式请求，C128、
256 次输出、每项间隔 10ms。平均首输出 19.3904→19.6474ms，TPOT +0.008%，
EOF +0.016%，吞吐 -0.008%；双方零错误。该对照的基线已包含其余优化，
不能用来证明整个组合相对原始 B 的增益。派生四元组在 review 时简化为同契约的标准四元组，
本轮不将旧产物的精确局部数字冒充最终二进制测量。

review 修正了借用消息在同步 delivery_end 前的额外克隆，并移除了派发选择新增的
每消息 Future 装箱；Data boundary 只保留原有一次装箱。新增测试覆盖拥有/借用、
同步/异步 end、成功/失败，以及 materialize 后 end 仍接收原事件。

用户明确要求「不用重新测试ci了，主要review完代码就push」，本次按该授权提交。
此前执行的 Control 集成测试为 154 通过、1 忽略、2 失败；两个 graph compiler
生产图 fixture 失败均在干净 `c1755dfe` 基线复现，涉及同一 Bagel 图，未更新 fixture。
最后的静态 Future 修正只做编译和空图验证，不宣称完整测试矩阵或模型 CI 已验收。
完整 core 单元测试、真实模型、MM/KV、跨机及其他 backend 的本轮 CI 未完成；
模型 CI/配套构建已按用户新要求停止。已有失败、作废实验和原始日志保留在本机
`artifacts/control-flow-minimal-review-20261126/` 及相应 `control-flow-minimal-b-*` 目录。

最终 review 后单次空图通过：C128、warmup128、正式512、stream256、delay10ms；零错误。
平均首输出 19.5181ms，TPOT 10.2488ms，
EOF 2639.0606ms，吞吐 48.4045 req/s。
含预热 640 条逐帧 value=1..256、物理终态和角色/Redis 关闭均核验通过；
核对实际加载 native 与最终源码哈希。这是单次 smoke，不作为严格性能非劣证明。
