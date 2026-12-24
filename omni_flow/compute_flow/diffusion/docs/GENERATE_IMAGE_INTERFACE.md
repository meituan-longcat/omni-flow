> 历史 V1 接口规范，保留用于迁移覆盖核对；当前实现入口见 [../README.md](../README.md)。

# Generate Image 输入、前缀与缓存接口设计

本文梳理 HunyuanImage-3 在 omni-flow 中的 T2I、TI2I、CFG、LLM prefill
和 DiT self-prefill 路径，并定义 `diffusion.generate_image` 的统一输入契约。
目标是让不同模式复用同一套 denoise 主流程，同时避免通过“字段是否存在”隐式猜测
前缀来源、图像布局或 cond/uncond KV 归属。

本文以当前已经验证质量正确的实现为基线：

- T2I 和 TI2I 共用 HunyuanImage-3 LLM backbone；
- TI2I 条件图同时提供 VAE token 和 ViT token；
- 条件图 token 使用真实二维空间 shape 构造 mRoPE；
- cond 和 uncond 是两个语义独立的分支，不得共享物理 slot；
- 当前稳定实现中，LLM prefill 路径复用 cond KV，uncond 在 diffusion 内按完整
  token 序列重算；
- `prompt_uncond_embs` 是可选的 embedding lookup 优化，不是正确性依赖。

## 1. 两类前缀执行方式

### 1.1 DiT self-prefill

代表图：`examples/hunyuan_image3_pipeline/e2e/graph_generate.py`。

Diffusion 收到完整 cond 序列及其 embedding，在第一次 denoise forward 中从位置
0 计算完整序列。若启用 diffusion 自有 KV 缓存，第一次 forward 后可保留静态
prefix，后续 step 仅计算动态 suffix。

当前图侧字段：

- `full_text_ids`，映射为 `prompt_input_ids`
- `full_text_emb`，映射为 `prompt_embs`
- CFG 时的 `prompt_uncond_input_ids`
- CFG 时可选的 `prompt_uncond_embs`
- TI2I 时的两路图像特征和空间 shape

此模式不依赖上游 LLM 已发布的 prefix KV。它适合独立 generate 接口、仅重启
diffusion、或希望让 diffusion 完全拥有 cond/uncond 缓存生命周期的场景。

### 1.2 LLM prefill 后复用 cond KV

代表图：`examples/hunyuan_image3_pipeline/e2e/graph_auto_dit.py`。

LLM 已经计算并发布 cond 静态前缀 KV，同时在 `history_info` 中记录 token hash，
并在 session `extra_metadata` 的模型 namespace 中保存短小的 attention/position block 元数据。Diffusion 每一步只提交
`dynamic_input_ids`，通过 prefix slot plan 读取已驻留的 cond KV。

当前稳定 CFG 行为是：

- cond：读取 LLM 发布的 cond prefix KV；
- uncond：使用 `prompt_uncond_input_ids` 在 diffusion 内从位置 0 完整重算；
- cond/uncond 使用不同 `req_pool_indices`、不同 slot 和不同写入区；
- uncond 不读取 cond prefix KV。

这种实现优先保证语义正确。后续可把 uncond 也升级为独立 prefill + 独立 KV
handle，但不能让它借用 cond 的 prefix slot。

## 2. 统一的逻辑序列

每个 CFG branch 都应被建模为：

```text
full sequence = static prefix + dynamic suffix
```

其中：

- static prefix：文本、历史对话、TI2I 条件图的 VAE/ViT token；
- dynamic suffix：本轮 timestep/guidance token 和待生成图像 patch token；
- cond 与 uncond 各自有一条完整逻辑序列；
- T2I 的 static prefix 不含条件图；
- TI2I 的 static prefix 按 prompt 中出现顺序包含一组或多组条件图。

推荐不要再把“cond 使用 KV、uncond 使用完整 IDs”硬编码为模型逻辑。应将两者都
归一为 `BranchInput`，每个 branch 独立声明其 prefix 来源。

```python
PrefixMode = Literal[
    "none",             # 没有静态 prefix
    "external_kv",      # LLM 或其他 role 已 publish KV
    "recompute_ids",    # diffusion 从完整 IDs 自 prefill
    "recompute_embeds", # diffusion 使用完整 IDs + 外部 embeddings 自 prefill
]

@dataclass
class BranchInput:
    prefix_mode: PrefixMode
    full_input_ids: Optional[Tensor] = None
    full_input_embeds: Optional[Tensor] = None
    dynamic_input_ids: Optional[Tensor] = None
    prefix: Optional["PrefixCacheRef"] = None
```

`full_input_embeds` 不能代替 `full_input_ids`：模型仍需要 IDs 定位 `<img>`、
生成 patch 等结构 token，并构造 attention/mRoPE。只有在额外提供等价的显式
scatter/layout metadata 时，才可省略 IDs。

## 3. 字段定义和消费位置

| 字段 | 规范类型 | 生产者 | 主要消费者 | 激活条件 | 作用 |
|---|---|---|---|---|---|
| `dynamic_input_ids` | `int32/int64 [B_cfg, N_dynamic]`，线上也可为 JSON rows | LLM preprocess/generate | diffusion stage、Hunyuan model | LLM prefill 路径必需 | 每步动态 suffix 的结构 token；不是任意文本 |
| `vae_latents` | `List[Tensor[N_vae_i, H]]` | VAE encode + patch embed | `_inject_cond_image_embeds` | TI2I 且 prompt 含 VAE image run | 替换每张条件图 VAE `<img>` 占位行 |
| `vit_spatial_shapes` | `Tensor[N_img,2]` 或 `List[Tensor[1,2]]` | Vision encode | mRoPE/layout builder | 有 `image_embeds` 时必需 | 每张图 ViT 有效网格 `(h,w)` |
| `vae_spatial_shapes` | 同上 | VAE encode | mRoPE/layout builder | 有 `vae_latents` 时必需 | 每张图 VAE patch 网格 `(h,w)` |
| `image_embeds` | `List[Tensor[N_vit_i,H]]` | Vision encoder/projector | `_inject_cond_image_embeds` | TI2I 且 prompt 含 ViT image run | 替换每张条件图 ViT `<img>` 占位行 |
| `full_text_ids` | `List[int]`，兼容名；规范名 `full_input_ids` | preprocess | diffusion self-prefill、结构解析 | DiT self-prefill 必需 | 完整 cond 序列，实际可能含文本、条件图和生成图占位，不只是 text |
| `full_text_emb` | `Tensor[N,H]`，兼容名；规范名 `full_input_embeds` | LLM embedding lookup | backbone forward | self-prefill 可选 | 跳过本地 `embed_tokens`；仍需 IDs |
| `prompt_uncond_input_ids` | `List[int]` | preprocess CFG tokenizer | diffusion uncond branch | 非 distilled CFG 且 `guidance_scale != 1` | 完整 uncond 序列 |
| `prompt_uncond_embs` | `Tensor[N_uncond,H]` | LLM embedding lookup | uncond self-prefill | 可选优化 | 跳过 uncond 的本地 embedding lookup，不减少 transformer prefill |
| `diffusion_params` | JSON/dict | entry/preprocess | latent prep、scheduler、denoise | 始终 | 尺寸、step、guidance、seed、distilled CFG 等 |
| `history_info` | global parameter | LLM/DiT cache owner | prefix matching、mask/position restore | external KV 或跨轮 history | 逻辑历史和 KV 对齐所需元数据 |
| `kv_cache` | global parameter | LLM/DiT cache owner | attention worker | `external_kv` 或内部 prefix reuse | 实际 K/V page 存储和 slot 注册 |

命名说明：

- `full_text_ids/full_text_emb` 是现有 graph 字段名，但序列不一定是纯文本。新内部
  API 应使用 `full_input_ids/full_input_embeds`；
- graph adapter 可继续接受旧名字，并在边界处一次性规范化；
- 不应在模型内部同时传播新旧别名。

## 4. 各场景的必需字段

| 场景 | cond prefix | uncond prefix | 图像字段 |
|---|---|---|---|
| T2I，GS=1，DiT self-prefill | `full_text_ids`；`full_text_emb` 可选 | 无 | 无 |
| T2I，CFG，DiT self-prefill | cond full IDs；emb 可选 | uncond full IDs；emb 可选 | 无 |
| TI2I，GS=1，DiT self-prefill | cond full IDs；emb 可选 | 无 | VAE/ViT embeds + 两类 shapes |
| TI2I，CFG，DiT self-prefill | cond full IDs；emb 可选 | uncond full IDs；emb 可选 | 按各 branch 的 prompt layout 提供 |
| T2I，GS=1，LLM prefill | cond `PrefixCacheRef` + `dynamic_input_ids` | 无 | 无 |
| T2I，CFG，LLM prefill | cond cache + dynamic | 独立 cache，或 uncond full IDs | 无 |
| TI2I，GS=1，LLM prefill | cond cache + dynamic | 无 | 若图像 embedding 已写入 prefix KV，denoise step 不必重复传；重算/校验时需要 |
| TI2I，CFG，LLM prefill | cond cache + dynamic | 独立 cache，或带图像布局的 uncond full IDs | 取决于 uncond 模板是否保留条件图 |

`cfg_distilled=true` 时 guidance 是模型输入的一部分，不应自动创建 classical CFG
uncond branch。是否需要两行必须由模型配置明确决定，不能只依据
`guidance_scale > 1` 猜测。

## 5. 多图数据契约

多图必须同时保留“prompt 顺序”和“每图边界”。禁止仅传一个无法恢复边界的扁平
Tensor。

对于 `N_img` 张条件图：

```python
image_embeds: List[Tensor[N_vit_i, H]]       # len == N_img
vae_latents: List[Tensor[N_vae_i, H]]        # len == N_img
vit_spatial_shapes: Tensor[N_img, 2]
vae_spatial_shapes: Tensor[N_img, 2]
```

约束：

1. 四个容器使用相同图像顺序，该顺序等于 prompt 中 image run 的出现顺序。
2. `N_vae_i` 必须覆盖该图 VAE run 的 placeholder 数；`h_vae*w_vae` 必须与
   有效二维 token 数一致。
3. `N_vit_i` 可以包含 padding，但 shape 描述的是有效二维网格；超出有效网格的
   token 必须按官方规则保持一维位置，不能硬铺成虚假的二维正方形。
4. 每张 joint image 的逻辑布局是 VAE block、固定 separator、ViT block；中间
   separator 不能被图像 embedding 覆盖。
5. 如果未来为了传输效率改成扁平 Tensor，必须同时传
   `offsets/lengths`，不能通过 shape 猜边界。
6. VAE 和 ViT 图片集合若允许不完全相同，应显式提供 `image_id`/run index 映射；
   当前 joint-image 路径应要求二者一一对应并 fail-fast。

建议的规范结构：

```python
@dataclass
class ConditionImage:
    image_id: str
    prompt_run_index: int
    vae_embeds: Optional[Tensor]
    vae_shape: Optional[tuple[int, int]]
    vit_embeds: Optional[Tensor]
    vit_shape: Optional[tuple[int, int]]
    separator_token_id: Optional[int]
```

graph 的四个并行字段只应存在于兼容/传输层，进入 diffusion 后立即 zip 成
`List[ConditionImage]` 并完成长度、shape、token run 校验。

## 6. KV 与 history 信息

### 6.1 PrefixCacheRef

建议 `generate_image` 不直接依赖零散的 `prefix_len/session/rid`，而接收显式引用：

```python
@dataclass
class PrefixCacheRef:
    owner: Literal["llm", "diffusion"]
    session_id: str
    request_id: str
    branch: Literal["cond", "uncond"]
    prefix_len: int
    token_hash: str
    layout_hash: str
    kv_generation: int
```

实际 KV tensor 仍放在全局 `kv_cache`，引用只描述如何安全解析它。cond/uncond
必须拥有不同 `request_id` 或显式不同 branch namespace。

### 6.2 history_info 的逻辑内容

当前链路涉及的 history 轴包括：

- `history_input_hash_ids`：用于 prefix page 匹配；
- `history_input_ids`：必要时恢复逻辑 token 序列；
- `history_input_embs`：按现有 LLM history 配置持久化；
- session `extra_metadata`：通用、版本化 namespace map；HunyuanImage3 仅保存
  很短的 block/position segment list，运行时重建当前 slice 的 mRoPE 和 mask。

`history_info` 是逻辑元数据，`kv_cache` 是物理状态。二者必须成对校验：

- history 长度必须等于 prefix slot 长度；
- prefix hash 命中但 slot 已释放时必须判定 miss 并重算；
- slot 存活但 `layout_hash` 不一致时禁止复用；
- compact layout metadata 必须与生成该 KV 时的 block 边界和 spatial shape 完全相同。

### 6.3 compact metadata 的读写和 chunk prefill

- 模型只实现 `_build_history_session_metadata`，返回 `(namespace, value)`；metadata 与
  history page mapping 统一通过 `append_to_global_parameters` 写入，不存在独立 setter。
- 多页 append 使用同一个 Redis `MULTI/EXEC` pipeline，page provider、session page list、
  `total_len` 和 namespace merge 一起提交；覆盖写会先按 `prefix_len` 丢弃失效 block 和尾部。
- generate 用 `get_session_metadata` 读取 compact metadata，并把 `joint_full` block 转为
  通用 `prefill_atomic_ranges`。当前条件由 graph 直接传入，缺口在消费端按范围读取。
- scheduler 的首次 prefill、续接 chunk 和 ignore-EOS 三条切分路径都必须把 seam 对齐到
  atomic range 起点或终点，禁止在双向 attention block 内切分。单个 block 大于
  `chunked_prefill_size` 时应在进入 engine 前 fail-fast。
- RequestCache 在 tensor 回读后调用模型注册的 `forward_input_builder`；Hunyuan builder
  将 compact metadata 一次性转换为当前 slice 的 mRoPE positions 与标准化 attention
  block IDs。普通、空 tensor-input 和 overlap prefetch 路径复用同一 hook。
- attention backend 只消费 hook 生成的标准化 block IDs，不再二次解释 session metadata；
  prefix rollback、chunk boundary、position 和 attention mask 仍共用同一事实来源。


### 6.4 完整 cache key

仅用 token IDs 作为缓存 key 对 TI2I 不够。至少应包含：

```text
model/checkpoint revision
tokenizer/chat-template revision
branch(cond/uncond)
full prefix token IDs or token hash
image feature content hashes
VAE/ViT spatial shapes and per-image offsets
image block layout and separator token
mRoPE positions/version
attention-mask layout/version
dtype and relevant model config
prefix length
```

`image_embeds` 和 `vae_latents` 的 buffer 地址不能作为内容 key。缓存发布前应确保
源 buffer 生命周期结束不会使已发布 KV 或 history 持有悬空引用。

## 7. 推荐的统一 generate_image 接口

对 graph 暴露的扁平接口可暂时保持兼容，但 diffusion backend 内部应立即转换为：

```python
@dataclass
class GenerateImageRequest:
    cond: BranchInput
    uncond: Optional[BranchInput]
    condition_images: list[ConditionImage]
    diffusion: DiffusionParams
    cache_context: CacheContext

@dataclass
class CacheContext:
    history_info: Optional[GlobalParameters]
    kv_cache: Optional[GlobalParameters]
    cond_prefix: Optional[PrefixCacheRef]
    uncond_prefix: Optional[PrefixCacheRef]
    publish_policy: Literal["none", "request", "session"]
```

逻辑入口：

```python
async def generate_image(
    meta: RequestMeta,
    request: GenerateImageRequest,
) -> AsyncIterator[GenerateImageOutput]:
    ...
```

现有 graph-flat 参数到规范接口的映射：

```text
prompt_input_ids/full_text_ids    -> cond.full_input_ids
prompt_embs/full_text_emb         -> cond.full_input_embeds
dynamic_input_ids                 -> cond.dynamic_input_ids
prompt_uncond_input_ids           -> uncond.full_input_ids
prompt_uncond_embs                -> uncond.full_input_embeds
image_embeds + vae_latents
  + vit/vae_spatial_shapes        -> condition_images
history_info + kv_cache
  + prefix_len/session/rid        -> cache_context + PrefixCacheRef
```

### 7.1 边界校验

进入 denoise 前必须一次性验证：

- 每个 branch 的 `prefix_mode` 与字段组合唯一且完整；
- `external_kv` 必须有 cache ref、非零 prefix 长度和可解析的 slot；
- `recompute_ids` 必须有完整 IDs；
- `recompute_embeds` 必须同时有完整 IDs 和等长 embeddings；
- `dynamic_input_ids` 的 CFG row 数、生成 patch 数和输出 resolution 一致；
- TI2I 四类图像字段的数量、顺序、hidden size、token 数和 shape 一致；
- cond/uncond cache ref 不指向相同可写物理 slot；
- external KV 的 layout/hash 不匹配时 fail-fast 或明确降级重算，禁止静默复用。

## 8. 最大化复用的推荐执行流程

### 8.1 当前安全基线

```text
LLM prefill cond -> publish cond KV
diffusion:
  cond   = resident prefix KV + dynamic suffix
  uncond = full recompute in independent scratch slots
```

这是当前已经验证 TI2I 质量正确的路径，应保留为 fallback。

### 8.2 下一阶段：Diffusion 同时拥有两条 prefix

第一次 denoise 前：

1. cond 若已有 LLM KV，校验后直接引用；否则 diffusion 自 prefill 并 publish；
2. uncond 由 diffusion 自 prefill 一次并 publish 到独立 namespace；
3. 每个 denoise step 对两条 branch 都只计算 dynamic suffix；
4. 请求结束时按 `publish_policy` 回收 request cache，或保留 session cache。

这是近期最推荐的复用方案：逻辑清晰，LLM 无需理解 uncond 的生成生命周期，
同时避免每个 step 重算 uncond transformer prefix。

### 8.3 可选：LLM 同时 publish cond/uncond

LLM 可以分别 prefill 两条序列并发布两个 `PrefixCacheRef`。该方案理论上复用最大，
但需要 LLM graph 清晰表达两条 branch、分别维护 history、图像布局和 slot
所有权。只有当 profile 证明 LLM 侧集中 prefill 有明显收益时再实现。

### 8.4 `prompt_uncond_embs` 的定位

`prompt_uncond_embs` 只省掉 embedding lookup：

- 不省 uncond transformer prefill；
- 传输量约为 `N_uncond * hidden_size * dtype_size`，通常远大于 IDs；
- 必须与模型权重、dtype、token IDs 和图像 scatter 结果绑定；
- 对 TI2I，如果 uncond 模板保留条件图，仅 lookup 的文本 embedding 还不完整，
  仍需按该 branch 的布局注入 VAE/ViT embeds。

因此默认应只传 `prompt_uncond_input_ids`，由 diffusion 本地 lookup。只有 benchmark
证明有收益且 producer/consumer 使用同一 embedding 权重版本时，才启用
`prompt_uncond_embs`。

## 9. 建议的重构顺序

1. 在 backend 边界增加 `GenerateImageRequest` 规范化和严格 validator，不改模型
   forward 行为。
2. 将现有 graph 的别名、JSON/list/Tensor 兼容解析集中到 adapter，删除 denoise
   stage 内的字段猜测。
3. 将 cond/uncond 都改成 `BranchInput + PrefixCacheRef`，保留“cond external KV +
   uncond recompute”作为默认策略。
4. 增加 diffusion-owned uncond prefix cache，首次 prefill 后逐 step 复用。
5. 再增加 diffusion-owned cond self-prefill cache，使 `graph_generate.py` 第一次
   full forward 后也只跑 dynamic suffix。
6. 最后评估 LLM 同时发布 cond/uncond，以及外部 full embeddings 的性能收益。

每一步都应分别覆盖：

- T2I/TI2I；
- GS=1/classical CFG/distilled CFG；
- 单图/多图；
- cache hit/miss/slot freed/layout mismatch；
- diffusion 单独重启但 history 或 KV 尚存/已失效。

正确性测试除 tensor shape 外，还应记录每个 step 两条 branch 的 prefix mode、
logical prefix hash、layout hash、prefix slot 摘要、dynamic token 数和 image run
映射。任何 cond/uncond slot 交叉、shape 猜测或静默 fallback 都应直接报错。
