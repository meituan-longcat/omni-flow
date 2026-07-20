# launch v2 测试

针对 `omni_flow/deploy/launch/config.py` 的 v2 schema 解析与 layout 推算的轻量
冒烟测试。不依赖 Ray，可在 CPU-only 机器上独立跑。

## 文件

| 文件 | 说明 |
|------|------|
| `_loader.py` | 工具：用 importlib 直接加载 `config.py`，绕过 `launch/__init__.py` 的级联 import |
| `test_config_v2.py` | 14 个用例：6 正面（hunyuan / 多副本 / 跨节点 / co-locate / 小数 / 归一化）+ 8 反面（v1 字段报错 / 整除 / per_node 一致 / bundle 对齐） |
| `test_layout_e2e_dry.py` | 3 个端到端 dry-run：模拟 `launch._launch_one_role` 把 `_bundle_slices` 注入 role_config 的过程，校验数据流 |
| `test_kv_barrier_planner.py` | 7 个用例：`plan_kv_barriers` 推算（3 role 共卡 / 单成员排除 / 单成员不生成 / TP=2 共卡 / 跨 group / 4 副本横向铺开 / `env_value` 序列化） |

> KV barrier 的 **wait helper**（``omni_flow.compute_flow.utils.kv_pool_barrier.wait``）
> 测试在 `omni_flow/compute_flow/utils/tests/test_kv_pool_barrier.py`。

## 跑法

环境：fluentllm（pydantic 等依赖装在 `/home/fluentllmenv`）。

```bash
# 选项 A：直接用 fluentllm 自带 python（无需激活 venv）
/home/fluentllmenv/bin/python3.11 omni_flow/deploy/launch/tests/test_config_v2.py
/home/fluentllmenv/bin/python3.11 omni_flow/deploy/launch/tests/test_layout_e2e_dry.py
/home/fluentllmenv/bin/python3.11 omni_flow/deploy/launch/tests/test_kv_barrier_planner.py

# 选项 B：source 项目环境后用 python 跑
source omni_flow/deploy/create_env_fluentllm.sh
python -m omni_flow.deploy.launch.tests.test_config_v2
python -m omni_flow.deploy.launch.tests.test_layout_e2e_dry
python -m omni_flow.deploy.launch.tests.test_kv_barrier_planner
```

成功时退出码 0，summary 行显示 `N passed, 0 failed`。
