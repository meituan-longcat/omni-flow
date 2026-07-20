# compute_flow/utils 测试

针对 ``omni_flow.compute_flow.utils`` 下基础设施模块的轻量单测。

## 文件

| 文件 | 说明 |
|------|------|
| `test_kv_pool_barrier.py` | 5 个用例：``wait()`` no-op / 3 线程并发 / 超时 / 含冒号 name 解析 / `SharedKVAndWeightManager.kv_pool_barrier` 方法封装 |

## 跑法

```bash
# 选项 A：直接用 fluentllm python（无需激活 venv）
/home/fluentllmenv/bin/python3.11 omni_flow/compute_flow/utils/tests/test_kv_pool_barrier.py

# 选项 B：source 项目环境后用 python
source omni_flow/deploy/create_env_fluentllm.sh
python -m omni_flow.compute_flow.utils.tests.test_kv_pool_barrier
```

成功时退出码 0，summary 行显示 ``N passed, 0 failed``。

## 关于 planner 测试

KV barrier **规划逻辑**（`plan_kv_barriers`）在 launch 域，对应测试在
`omni_flow/deploy/launch/tests/test_kv_barrier_planner.py`，与 layout
推算一起跑。
