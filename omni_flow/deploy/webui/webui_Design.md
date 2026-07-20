# Omni-Flow WebUI 设计文档（最终实现对齐版）

## 1. 目标与范围

本文档以当前代码实现为准，覆盖以下内容：

- `webui/model.yaml` 的实际可用 schema
- Catalog 加载、校验、状态探测与路由行为
- 前端 `buildRequestPayload` 与三个 Entry 的顶层 OpenAI 字段对齐
- `task` 分类语义与示例约束
- README 路径的后端安全解析规则

本文档只描述**已实现行为**与可验证约束，不包含未落地的多后端调度算法设想。

---

## 2. 当前实现基线

### 2.1 WebUI 请求链路

- 浏览器：`omni_flow/deploy/webui/static/app.js`
- 代理后端：`omni_flow/deploy/webui/server.py`
- Catalog：`catalog_loader.py` + `catalog_backend.py` + `catalog_probe.py`
- 示例 Entry：
  - `examples/longcat_next/entry.py`
  - `examples/deepseek_v2_llm_only/entry.py`
  - `examples/hunyuan_image3_pipeline/e2e/entry.py`

### 2.2 代理接口

- `GET /api/models`、`GET /v1/models`
- `POST /api/chat`、`POST /v1/chat/completions`
- `POST /api/interrupt`
- `GET /api/catalog`、`GET /api/catalog/status`、`POST /api/catalog/refresh`

---

## 3. `webui/model.yaml` 实际 Schema

Catalog Loader 会扫描目录树下的 `**/webui/model.yaml`，并支持下列结构（可混用）：

- `service` / `services`
- `models` / `model`
- `tasks[].modes[].models[]`
- `catalog.models`
- 兼容字段：`backends`（映射为 service）

### 3.1 顶层字段（当前实现）

```yaml
service: {...}
models: [...]

# 可选：作为 service/model 的默认值（会向下合并）
readme_path: README.md
launch:
  command: bash omni_flow/examples/xxx/start.sh
  prerequisites:
    - bash omni_flow/deploy/start_redis.sh
  readme: README.md
  health_url: http://127.0.0.1:8181/health
```

说明：

- 顶层 `launch` 与 `readme_path/readme` 会被合并到 service/model（模型或服务可再局部覆盖）
- 不建议写机器绝对路径 `cwd`，示例统一使用 repo 相对命令

### 3.2 service 字段

```yaml
service:
  id: longcat-next-local
  name: LongCat Next (local)
  base_url: http://127.0.0.1:8181
  description: optional
  readme_path: README.md
  launch: {...}
  request_defaults: {...}
  capabilities: {...}
  constraints: {...}
```

约束：

- `base_url` 必须是纯 `http(s)://host[:port]` origin（不能带 path/query/fragment）
- `readme_path/readme` 会被安全解析（见第 7 节）

### 3.3 model 字段

```yaml
models:
  - id: longcat-next-chat
    family: longcat-next
    family_label: LongCat Next
    task: dialog
    task_label: Dialog
    mode: chat
    mode_label: Chat
    service_id: longcat-next-local
    readme_path: README.md
    launch: {...}
    request_defaults: {...}
    capabilities: {...}
    constraints: {...}
    parameters:
      - id: max_tokens
        type: integer
        default: 512
        min: 1
        max: 8192
        step: 1
        request_path: max_tokens
```

参数规则：

- `request_path` 缺省时默认等于参数 `id`
- 前端通过点路径写入请求体（如 `sampling_params.top_k`）

---

## 4. Catalog 加载与状态流程

### 4.1 加载流程

1. 从 `OMNI_WEBUI_CATALOG_ROOTS` 或默认 roots 扫描 `model.yaml`
2. 解析 YAML，提取 services/models
3. 合并顶层 `launch/readme` 默认值
4. 校验并记录 issue（重复 ID、无效 URL、README 越界等）
5. 产出 registry（models/tasks/modes/parameters/services）

### 4.2 状态探测

`catalog_probe.py` 会对每个 service 探测：

- `GET {base_url}/health`
- `GET {base_url}/v1/models`

并分类：`running | stopped | unhealthy | mismatch | unknown`。

### 4.3 UI 可见信息

服务卡片可显示：

- 启动命令 `launch.command`
- 前置依赖 `launch.prerequisites`
- README 路径 `readme_path`

阻断发送时会给出对应启动提示。

---

## 5. 前端请求构造与 OpenAI 顶层字段

`static/app.js` 的 `buildRequestPayload(messages)` 生成逻辑：

1. 复制 `model.request_defaults`
2. 强制写入顶层：
   - `model`
   - `messages`
   - `stream=true`
   - `metadata.session_id`
3. 将参数面板值按 `request_path` 写入顶层/嵌套字段

标准核心字段保持一致：

- `model`
- `messages`
- `stream`
- `metadata`（包含 `session_id`）

扩展参数通过 `request_path` 注入，如：

- `max_tokens`
- `temperature`
- `sampling_params.*`
- `diffusion_params.*`
- `input_extra_infos.*`
- `bot_task`
- `need_ratio`
- `raw_text`

---

## 6. 三个示例 Entry 对齐约束

### 6.1 LongCat Next

Entry：`examples/longcat_next/entry.py`

- 读取顶层 `max_tokens/temperature`
- 读取顶层 `sampling_params`
- 读取顶层 `input_extra_infos`
- `task` 对外暴露：
  - `dialog`
  - `image_generation`
  - `speech_generation`

### 6.2 DeepSeek V2 LLM Only

Entry：`examples/deepseek_v2_llm_only/entry.py`

- 接受标准 OpenAI 顶层：`max_tokens`、`temperature`
- 接受顶层 `sampling_params`、`raw_text`
- 内部再封装为 `input_request` 发往图执行
- 配置与前端不应使用 `input_request.*` 的 `request_path`
- `task` 对外暴露：`dialog`

### 6.3 Hunyuan Image3 E2E

Entry：`examples/hunyuan_image3_pipeline/e2e/entry.py`

- OpenAI 请求读顶层：`model/messages/stream/metadata`
- 扩展字段读顶层：
  - `sampling_params`
  - `diffusion_params`
  - `bot_task`
  - `need_ratio`
  - `system_prompt`
  - `use_system_prompt`
  - `infer_align_image_size`
- 对外 `task`：
  - `understanding`
  - `generation`
  - `automatic`
- 内部派发任务（实现细节）：`understand/generate/auto_split`

---

## 7. README 安全解析规则

README 路径在 `catalog_loader.py` 中按以下策略处理：

- 相对路径相对于配置锚点目录解析
- 必须位于仓库内（越界会被忽略并记 warning）
- 文件名必须以 `README` 开头
- 文件必须存在且为普通文件
- 最终在 catalog 中保存 repo 相对路径

这保证了 README 配置可用且不会引入路径穿越风险。

---

## 8. `task` 分类规范（当前约束）

为避免所有模式都标记为 `chat`，当前示例统一使用显式分类：

- `understanding`
- `generation`
- `automatic`
- `dialog`
- `image_generation`
- `speech_generation`

前端任务分组以 catalog 返回 `task/task_label` 为准。

---

## 9. 非目标（未实现能力）

以下能力不属于当前实现，应避免在文档中描述为已落地：

- `weighted_rr` / `failover_only` 等调度策略
- `default_backend` + 动态后端选择
- 多后端重试链路与熔断编排

当前路由是**按 catalog 中 `model -> service_id` 的确定性映射**。

---

## 10. 验收检查清单

- Catalog 能加载并显示 `launch.command / launch.prerequisites / readme_path`
- 三个 `webui/model.yaml` 不含绝对 `cwd`
- Hunyuan 的 `bot_task/need_ratio` 使用顶层 `request_path`
- DeepSeek 的 `max_tokens/temperature` 为顶层字段，未使用 `input_request.*`
- 前端请求始终包含 `model/messages/stream/metadata.session_id`
- `task` 分类显式且语义化，不再统一为 `chat`
