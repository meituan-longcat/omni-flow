"""resource.yaml v2 schema 解析与校验：14 个用例。

正面用例（6）：覆盖 hunyuan_image3 / 多副本 / 跨节点 / co-locate / 小数 / layer 归一化
反面用例（8）：覆盖 v1 字段报错 / 整除 / 小数限制 / per_node 不一致 / bundle 数对不上

跑法：
    /home/fluentllmenv/bin/python3.11 \
        omni_flow/deploy/launch/tests/test_config_v2.py
（或使用项目环境：source omni_flow/deploy/create_env_fluentllm.sh && python -m omni_flow.deploy.launch.tests.test_config_v2 ）
"""

import os
import sys
import tempfile
import textwrap

# 加载 config 模块（避免触发 launch/__init__.py 的级联 import）
_TEST_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _TEST_DIR)
from _loader import load_config_module  # noqa: E402

config_mod = load_config_module()
parse_resource_config = config_mod.parse_resource_config


def write_yaml(content):
    f = tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False)
    f.write(textwrap.dedent(content))
    f.close()
    return f.name


CASES_OK = {
    "hunyuan_image3 (TP=2 单节点)": """
        resources:
          resource_groups:
            - name: decode_group
              memory_manager:
                global_params_namespace: test-hunyuan
                cpu_capacity_gb: 8
              roles:
                - name: llm
                  resource:
                    replicas: 1
                    accelerator: 2
                - name: entry
                  resource:
                    replicas: 1
                    cpu: 2
    """,
    "8 卡 4 副本 TP=2": """
        resources:
          resource_groups:
            - name: g
              roles:
                - name: llm
                  resource:
                    replicas: 4
                    accelerator: 2
    """,
    "双节点 TP=16": """
        resources:
          resource_groups:
            - name: g
              roles:
                - name: llm
                  resource:
                    replicas: 1
                    accelerator: 16
                    nodes: 2
    """,
    "flux 三个 GPU role co-locate (3 layer)": """
        resources:
          resource_groups:
            - name: g
              roles:
                - name: text_encoder
                  resource: { replicas: 1, accelerator: 1, layer: 0 }
                - name: diffusion
                  resource: { replicas: 1, accelerator: 1, layer: 1 }
                - name: decoder
                  resource: { replicas: 1, accelerator: 1, layer: 2 }
                - name: entry
                  resource: { replicas: 1, cpu: 2 }
    """,
    "PD 同 layer (2 卡横向铺开) + KV-offload 小数 (跨 layer co-locate)": """
        resources:
          resource_groups:
            - name: g
              roles:
                - name: prefill
                  resource: { replicas: 1, accelerator: 1, layer: 0 }
                - name: decode
                  resource: { replicas: 1, accelerator: 1, layer: 0 }
                - name: kv_offload
                  resource: { replicas: 2, accelerator: 0.5, nodes: 1, layer: 1 }
    """,
    "layer 编号归一化 (0/3/7 → 0/1/2)": """
        resources:
          resource_groups:
            - name: g
              roles:
                - name: a
                  resource: { replicas: 1, accelerator: 1, layer: 0 }
                - name: b
                  resource: { replicas: 1, accelerator: 1, layer: 3 }
                - name: c
                  resource: { replicas: 1, accelerator: 1, layer: 7 }
    """,
    "跨节点均匀分布 (llm+diffusion 双 layer0 → 2 node, vision/decoder 各 2 replica 轮询)": """
        resources:
          resource_groups:
            - name: g
              roles:
                - name: llm
                  resource: { replicas: 1, accelerator: 2, layer: 0 }
                - name: diffusion
                  resource: { replicas: 1, accelerator: 2, layer: 0 }
                - name: vision
                  resource: { replicas: 2, accelerator: 1, layer: 1 }
                - name: decoder
                  resource: { replicas: 2, accelerator: 1, layer: 1 }
    """,
    "placement_strategy 显式 STRICT_SPREAD 合法": """
        resources:
          resource_groups:
            - name: g
              placement_strategy: STRICT_SPREAD
              roles:
                - name: llm
                  resource: { replicas: 1, accelerator: 2, layer: 0 }
                - name: diffusion
                  resource: { replicas: 1, accelerator: 2, layer: 0 }
    """,
    "layer≥1 整 bundle 跨节点 nodes 一致 (acc=4 nodes=2, acc_per_node=2)": """
        resources:
          resource_groups:
            - name: g
              roles:
                - name: a
                  resource: { replicas: 1, accelerator: 2, layer: 0 }
                - name: b
                  resource: { replicas: 1, accelerator: 2, layer: 0 }
                - name: big
                  resource: { replicas: 1, accelerator: 4, nodes: 2, layer: 1 }
    """,
}

# 精确断言用例：(role -> 期望 slices, 期望 local_ids)。
# 验证布局推算的确定性结果，而不仅仅是「不抛异常」。
CASES_EXACT = {
    "跨节点均匀分布 round-robin": (
        """
        resources:
          resource_groups:
            - name: g
              roles:
                - name: llm
                  resource: { replicas: 1, accelerator: 2, layer: 0 }
                - name: diffusion
                  resource: { replicas: 1, accelerator: 2, layer: 0 }
                - name: vision
                  resource: { replicas: 2, accelerator: 1, layer: 1 }
                - name: decoder
                  resource: { replicas: 2, accelerator: 1, layer: 1 }
        """,
        {
            "num_nodes": 2,
            "role_slices": {
                "llm": [[0]], "diffusion": [[1]],
                "vision": [[0], [1]], "decoder": [[0], [1]],
            },
            "role_local_ids": {
                "vision": [[[0]], [[0]]], "decoder": [[[1]], [[1]]],
            },
        },
    ),
    "单节点 hunyuan 子集模式不变 (vision=cuda0, decoder=cuda1)": (
        """
        resources:
          resource_groups:
            - name: g
              roles:
                - name: llm
                  resource: { replicas: 1, accelerator: 2, layer: 0 }
                - name: diffusion
                  resource: { replicas: 1, accelerator: 2, layer: 1 }
                - name: vision
                  resource: { replicas: 1, accelerator: 1, layer: 2 }
                - name: decoder
                  resource: { replicas: 1, accelerator: 1, layer: 2 }
        """,
        {
            "num_nodes": 1,
            "role_slices": {"vision": [[0]], "decoder": [[0]]},
            "role_local_ids": {"vision": [[[0]]], "decoder": [[[1]]]},
        },
    ),
    "多机资源组内 CPU-only entry 优先跨机分散再机内分配": (
        """
        resources:
          resource_groups:
            - name: g
              roles:
                - name: prefill
                  resource: { replicas: 1, accelerator: 4, nodes: 1, layer: 0, cpu: 4 }
                - name: decode
                  resource: { replicas: 1, accelerator: 4, nodes: 1, layer: 0, cpu: 4 }
                - name: entry
                  resource: { replicas: 3, cpu: 2 }
        """,
        {
            "num_nodes": 2,
            "role_slices": {
                "prefill": [[0]],
                "decode": [[1]],
                "entry": [[0], [1], [0]],
            },
            "cpu_per_bundle": [8.0, 6.0],
        },
    ),
    "纯 CPU 多机资源组按 nodes 分散 entry": (
        """
        resources:
          resource_groups:
            - name: g
              roles:
                - name: entry
                  resource: { replicas: 2, nodes: 2, cpu: 2 }
        """,
        {
            "num_nodes": 2,
            "role_slices": {
                "entry": [[0], [1]],
            },
            "cpu_per_bundle": [2.0, 2.0],
        },
    ),
}

CASES_BAD = {
    "MemoryManager 缺少 Redis namespace 报错": """
        resources:
          resource_groups:
            - name: g
              memory_manager:
                cpu_capacity_gb: 4
              roles:
                - name: entry
                  resource: { replicas: 1, cpu: 1 }
    """,
    "未知 ray 字段报错": """
        resources:
          ray:
            worker_ready_timout_seconds: 999
          resource_groups:
            - name: g
              roles:
                - name: llm
                  resource: { accelerator: 1 }
    """,
    "min_group_count=0 报错": """
        resources:
          resource_groups:
            - name: g
              min_group_count: 0
              roles:
                - name: llm
                  resource: { accelerator: 1 }
    """,
    "未知 role 字段报错": """
        resources:
          resource_groups:
            - name: g
              roles:
                - name: llm
                  ray_actor_option: {}
                  resource: { accelerator: 1 }
    """,
    "CPU affinity 百分比总和不是 100": """
        resources:
          resource_groups:
            - name: g
              cpu_affinity:
                enabled: true
                percentages: {llm: 80}
              roles:
                - name: llm
                  resource: { replicas: 1, accelerator: 1 }
    """,
    "CPU affinity 百分比缺少模块": """
        resources:
          resource_groups:
            - name: g
              cpu_affinity:
                enabled: true
                percentages: {llm: 100}
              roles:
                - name: llm
                  resource: { replicas: 1, accelerator: 1 }
                - name: entry
                  resource: { replicas: 1, cpu: 1 }
    """,
    "v1 字段 num_nodes 报错": """
        resources:
          resource_groups:
            - name: g
              num_nodes: 1
              accelerators_per_node: 2
              roles:
                - name: llm
                  resource: { replicas: 1, accelerator: 2 }
    """,
    "v1 字段 placement 报错": """
        resources:
          resource_groups:
            - name: g
              roles:
                - name: llm
                  resource: { replicas: 1, accelerator: 2 }
                  placement: { accelerator_cards: "0,1" }
    """,
    "v1 字段 resources(复数) 报错": """
        resources:
          resource_groups:
            - name: g
              roles:
                - name: llm
                  resources: { accelerator: 2 }
                  replicas: 1
    """,
    "accelerator 不被 nodes 整除": """
        resources:
          resource_groups:
            - name: g
              roles:
                - name: llm
                  resource: { replicas: 1, accelerator: 3, nodes: 2 }
    """,
    "layer 0 用小数": """
        resources:
          resource_groups:
            - name: g
              roles:
                - name: llm
                  resource: { replicas: 1, accelerator: 0.5, layer: 0 }
    """,
    "小数 + 跨节点": """
        resources:
          resource_groups:
            - name: g
              roles:
                - name: a
                  resource: { replicas: 1, accelerator: 1, layer: 0 }
                - name: b
                  resource: { replicas: 1, accelerator: 0.5, nodes: 2, layer: 1 }
    """,
    "layer 0 内 per_node 不一致": """
        resources:
          resource_groups:
            - name: g
              roles:
                - name: a
                  resource: { replicas: 1, accelerator: 4, nodes: 1 }
                - name: b
                  resource: { replicas: 1, accelerator: 2, nodes: 1 }
    """,
    "layer N bundle 数对不上 layer 0": """
        resources:
          resource_groups:
            - name: g
              roles:
                - name: prefill
                  resource: { replicas: 1, accelerator: 1, layer: 0 }
                - name: decode
                  resource: { replicas: 1, accelerator: 1, layer: 0 }
                - name: kv
                  resource: { replicas: 5, accelerator: 0.5, layer: 1 }
    """,
    "placement_strategy 非法值报错": """
        resources:
          resource_groups:
            - name: g
              placement_strategy: SPREAD_OUT
              roles:
                - name: llm
                  resource: { replicas: 1, accelerator: 2, layer: 0 }
    """,
    "layer≥1 整 bundle nodes 错配 (acc=2 nodes=2 但只占1 bundle)": """
        resources:
          resource_groups:
            - name: g
              roles:
                - name: a
                  resource: { replicas: 1, accelerator: 2, layer: 0 }
                - name: b
                  resource: { replicas: 1, accelerator: 2, layer: 0 }
                - name: bad
                  resource: { replicas: 1, accelerator: 2, nodes: 2, layer: 1 }
    """,
    "layer≥1 子集模式 nodes>1 报错 (acc=2<4, nodes=2)": """
        resources:
          resource_groups:
            - name: g
              roles:
                - name: a
                  resource: { replicas: 1, accelerator: 4, layer: 0 }
                - name: sub
                  resource: { replicas: 1, accelerator: 2, nodes: 2, layer: 1 }
    """,
}


def main() -> int:
    n_pass, n_fail = 0, 0
    print("=" * 72)
    print("正面用例：")
    print("=" * 72)
    for name, content in CASES_OK.items():
        path = write_yaml(content)
        try:
            cfg = parse_resource_config(path)
            for g in cfg["resources"]["resource_groups"]:
                layout = g["_layout"]
                print(f"  ✓ {name}")
                print(f"      group='{g['name']}' acc_total={layout['acc_total']} "
                      f"num_nodes={layout['num_nodes']} acc_per_node={layout['acc_per_node']}")
                for rname, slices in layout["role_slices"].items():
                    print(f"        role={rname:15s} layer={layout['role_layers'].get(rname)}  bundles={slices}")
            n_pass += 1
        except Exception as e:
            print(f"  ✗ {name}: 意外失败 → {type(e).__name__}: {e}")
            n_fail += 1
        finally:
            os.unlink(path)

    print()
    print("=" * 72)
    print("反面用例（应报错）：")
    print("=" * 72)
    for name, content in CASES_BAD.items():
        path = write_yaml(content)
        try:
            parse_resource_config(path)
            print(f"  ✗ {name}: 应当报错但通过了")
            n_fail += 1
        except Exception as e:
            short = str(e).replace("\n", " | ")[:200]
            print(f"  ✓ {name}")
            print(f"      → {type(e).__name__}: {short}")
            n_pass += 1
        finally:
            os.unlink(path)

    # MemoryManager 的正式调优字段应通过 strict schema，同时未知字段仍须拒绝。
    path = write_yaml("""
        resources:
          resource_groups:
            - name: mm_options
              memory_manager:
                disaggregation_gid_index: 7
                global_params_cpu_radio: 2
                preload_feedback_tier: l3
                watermark_offload_enabled: true
                watermark_trigger_free_ratio: 0.15
                watermark_target_free_ratio: 0.30
                watermark_interval_s: 0.25
                watermark_max_slots_per_task: 16
                offload_timeout_ms: 3500
                global_params_ssd_path: /local_nvme/omni-flow-test
                global_params_model_path: /models/hunyuan-image3
                global_params_namespace: hunyuan-image3-v1
              roles:
                - name: entry
                  resource: { replicas: 1, cpu: 1 }
    """)
    try:
        mm = parse_resource_config(path)["resources"]["resource_groups"][0]["memory_manager"]
        if (
            mm["disaggregation_gid_index"] == 7
            and mm["preload_feedback_tier"] == "l3"
            and mm["watermark_offload_enabled"] is True
            and mm["watermark_trigger_free_ratio"] == 0.15
            and mm["watermark_target_free_ratio"] == 0.30
            and mm["watermark_max_slots_per_task"] == 16
            and mm["offload_timeout_ms"] == 3500
            and mm["global_params_ssd_path"] == "/local_nvme/omni-flow-test"
            and mm["global_params_model_path"] == "/models/hunyuan-image3"
            and mm["global_params_namespace"] == "hunyuan-image3-v1"
        ):
            print("  ✓ MemoryManager 正式调优字段")
            n_pass += 1
        else:
            print(f"  ✗ MemoryManager 正式调优字段: {mm}")
            n_fail += 1
    finally:
        os.unlink(path)

    path = write_yaml("""
        resources:
          resource_groups:
            - name: watermark_default
              memory_manager:
                global_params_namespace: watermark-default
                global_params_cpu_radio: 2
              roles:
                - name: entry
                  resource: { replicas: 1, cpu: 1 }
    """)
    try:
        mm = parse_resource_config(path)["resources"]["resource_groups"][0]["memory_manager"]
        if (
            mm["preload_feedback_tier"] == "l2"
            and mm["watermark_offload_enabled"] is None
            and mm["watermark_max_slots_per_task"] == 32
            and mm["offload_timeout_ms"] is None
        ):
            print("  ✓ launcher 保留 runtime timeout/env fallback")
            n_pass += 1
        else:
            print(f"  ✗ MemoryManager 默认值: {mm}")
            n_fail += 1
    finally:
        os.unlink(path)

    path = write_yaml("""
        resources:
          resource_groups:
            - name: unsafe_watermark
              memory_manager:
                global_params_namespace: unsafe-watermark
                global_params_cpu_radio: 2
                offload_metadata_strict: false
                watermark_offload_enabled: true
              roles:
                - name: entry
                  resource: { replicas: 1, cpu: 1 }
    """)
    try:
        try:
            parse_resource_config(path)
        except Exception as exc:
            if "offload_metadata_strict" in str(exc):
                print("  ✓ 已移除的 v1 MM 字段被配置门禁拒绝")
                n_pass += 1
            else:
                print(f"  ✗ non-strict watermark 错误不明确: {exc}")
                n_fail += 1
        else:
            print("  ✗ non-strict watermark 未被配置门禁拒绝")
            n_fail += 1
    finally:
        os.unlink(path)

    # Recompute policy belongs to each GlobalParameters graph definition;
    # resource-level policy names are rejected instead of becoming a second
    # source of truth.
    for removed_field in (
        "global_params_recomputable",
        "offload_require_alternate_provider",
    ):
        path = write_yaml(f"""
            resources:
              resource_groups:
                - name: removed_policy
                  memory_manager:
                    global_params_namespace: removed-policy
                    {removed_field}: true
                  roles:
                    - name: entry
                      resource: {{ replicas: 1, cpu: 1 }}
        """)
        try:
            try:
                parse_resource_config(path)
            except Exception as exc:
                if "Extra inputs are not permitted" in str(exc):
                    print(f"  ✓ removed field {removed_field} rejected")
                    n_pass += 1
                else:
                    print(f"  ✗ removed field {removed_field} error unclear: {exc}")
                    n_fail += 1
            else:
                print(f"  ✗ removed field {removed_field} was accepted")
                n_fail += 1
        finally:
            os.unlink(path)

    # 混合 group 的 CPU 必须按 actor 实际落点逐 bundle 累加：GPU role 的 CPU
    # 不能漏算，CPU-only role 也不能重复申请到其它 bundle。
    path = write_yaml("""
        resources:
          resource_groups:
            - name: cpu_layout
              roles:
                - name: gpu_a
                  resource: { replicas: 1, accelerator: 1, cpu: 4 }
                - name: gpu_b
                  resource: { replicas: 1, accelerator: 1, cpu: 6 }
                - name: entry
                  resource: { replicas: 1, cpu: 2 }
    """)
    try:
        layout = parse_resource_config(path)["resources"]["resource_groups"][0]["_layout"]
        if layout.get("cpu_per_bundle") == [6.0, 6.0]:
            print("  ✓ CPU 按 bundle 精确累计")
            n_pass += 1
        else:
            print(f"  ✗ CPU 按 bundle 精确累计: {layout.get('cpu_per_bundle')}")
            n_fail += 1
    finally:
        os.unlink(path)

    print()
    print("=" * 72)
    print("精确断言用例（校验 slices/local_ids 确定性结果）：")
    print("=" * 72)
    for name, (content, expect) in CASES_EXACT.items():
        path = write_yaml(content)
        try:
            cfg = parse_resource_config(path)
            layout = cfg["resources"]["resource_groups"][0]["_layout"]
            errs = []
            if "num_nodes" in expect and layout["num_nodes"] != expect["num_nodes"]:
                errs.append(f"num_nodes={layout['num_nodes']} != {expect['num_nodes']}")
            for r, exp in expect.get("role_slices", {}).items():
                if layout["role_slices"].get(r) != exp:
                    errs.append(f"{r}.slices={layout['role_slices'].get(r)} != {exp}")
            for r, exp in expect.get("role_local_ids", {}).items():
                if layout["role_local_ids"].get(r) != exp:
                    errs.append(f"{r}.local_ids={layout['role_local_ids'].get(r)} != {exp}")
            if "cpu_per_bundle" in expect and layout.get("cpu_per_bundle") != expect["cpu_per_bundle"]:
                errs.append(f"cpu_per_bundle={layout.get('cpu_per_bundle')} != {expect['cpu_per_bundle']}")
            if errs:
                print(f"  ✗ {name}: " + " | ".join(errs))
                n_fail += 1
            else:
                print(f"  ✓ {name}")
                n_pass += 1
        except Exception as e:
            print(f"  ✗ {name}: 意外失败 → {type(e).__name__}: {e}")
            n_fail += 1
        finally:
            os.unlink(path)

    print()
    print("=" * 72)
    for invalid in ("l1", "auto", 3):
        try:
            config_mod.MemoryManagerConfig(preload_feedback_tier=invalid)
        except ValueError:
            n_pass += 1
        else:
            n_fail += 1
            print(f"  ✗ invalid feedback tier accepted: {invalid}")
    valid_gb = config_mod.MemoryManagerConfig(
        global_params_namespace="test-gb",
        global_params_cpu_capacity_gb=16.5,
        global_params_ssd_capacity_gb=128.0,
        global_params_ssd_path="/tmp/ssd-cache",
    )
    assert valid_gb.global_params_cpu_capacity_gb == 16.5
    assert valid_gb.global_params_ssd_capacity_gb == 128.0
    n_pass += 1
    valid_ratio = config_mod.MemoryManagerConfig(
        global_params_namespace="test-ratio",
        global_params_cpu_ratio=1.5,
        global_params_ssd_ratio=4.0,
        global_params_ssd_path="/tmp/ssd-cache",
    )
    assert valid_ratio.global_params_cpu_ratio == 1.5
    assert valid_ratio.global_params_cpu_radio == 1.5
    assert valid_ratio.global_params_ssd_ratio == 4.0
    assert valid_ratio.global_params_ssd_radio == 4.0
    n_pass += 1
    for bad_kwargs in (
        dict(global_params_namespace="x", global_params_cpu_radio=1.0, global_params_cpu_capacity_gb=8.0),
        dict(global_params_namespace="x", global_params_ssd_radio=1.0, global_params_ssd_capacity_gb=8.0),
        dict(global_params_namespace="x", global_params_cpu_ratio=1.0, global_params_cpu_capacity_gb=8.0),
        dict(global_params_namespace="x", global_params_ssd_ratio=1.0, global_params_ssd_capacity_gb=8.0),
        dict(global_params_namespace="x", global_params_cpu_ratio=1.0, global_params_cpu_radio=2.0),
        dict(global_params_namespace="x", global_params_ssd_ratio=1.0, global_params_ssd_radio=2.0),
        dict(global_params_namespace="x", global_params_cpu_capacity_gb=-1.0),
        dict(global_params_namespace="x", global_params_ssd_capacity_gb=-0.5),
    ):
        try:
            config_mod.MemoryManagerConfig(**bad_kwargs)
        except ValueError:
            n_pass += 1
        else:
            n_fail += 1
            print(f"  ✗ invalid GB tier config accepted: {bad_kwargs}")

    override_path = write_yaml("""
        resources:
          resource_groups:
            - name: acc_group
              accelerator_kind: GPU
              memory_manager:
                global_params_namespace: override-test
                cpu_capacity_gb: 4
              roles:
                - name: llm
                  resource: {replicas: 1, accelerator: 2}
            - name: cpu_only_group
              accelerator_kind: GPU
              roles:
                - name: entry
                  resource: {replicas: 1, cpu: 2}
    """)
    saved_env = {
        key: os.environ.get(key)
        for key in ("OMNI_FLOW_ACCELERATOR_KIND", "OMNI_FLOW_ENABLE_NPU_DEVICE_POOLS")
    }
    try:
        os.environ["OMNI_FLOW_ACCELERATOR_KIND"] = "npu"
        os.environ["OMNI_FLOW_ENABLE_NPU_DEVICE_POOLS"] = "1"
        parsed = parse_resource_config(override_path)
        groups = parsed["resources"]["resource_groups"]
        assert groups[0]["accelerator_kind"] == config_mod.AcceleratorKind.NPU
        assert groups[0]["memory_manager"]["enable_npu_device_pools"] is True
        assert groups[1]["accelerator_kind"] == config_mod.AcceleratorKind.GPU
        n_pass += 1

        for bad_env in (
            {"OMNI_FLOW_ACCELERATOR_KIND": "FPGA", "OMNI_FLOW_ENABLE_NPU_DEVICE_POOLS": ""},
            {"OMNI_FLOW_ACCELERATOR_KIND": "NPU", "OMNI_FLOW_ENABLE_NPU_DEVICE_POOLS": "maybe"},
        ):
            os.environ.update(bad_env)
            try:
                parse_resource_config(override_path)
            except ValueError:
                n_pass += 1
            else:
                n_fail += 1
                print(f"  ✗ invalid accelerator env override accepted: {bad_env}")
        os.environ["OMNI_FLOW_ACCELERATOR_KIND"] = "NPU"
        os.environ.pop("OMNI_FLOW_ENABLE_NPU_DEVICE_POOLS", None)
        os.environ["OMNI_FLOW_ENABLE_DEVICE_POOLS"] = "1"
        cfg_generic = parse_resource_config(override_path)
        mm_generic = cfg_generic["resources"]["resource_groups"][0]["memory_manager"]
        if mm_generic["enable_device_pools"] is True and mm_generic["enable_npu_device_pools"] is True:
            n_pass += 1
        else:
            n_fail += 1
            print(f"  ✗ OMNI_FLOW_ENABLE_DEVICE_POOLS not propagated: {mm_generic}")
        os.environ.pop("OMNI_FLOW_ENABLE_DEVICE_POOLS", None)
    finally:
        for key, value in saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        os.unlink(override_path)

    print(f"summary: {n_pass} passed, {n_fail} failed")
    print("=" * 72)
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
