"""端到端 dry-run：parse_resource_config → 模拟 launch._launch_one_role 的注入路径。

不真起 Ray actor，只走到 RayWorkerGroup.__init__ 之前的所有逻辑，确认数据流通：
    config 推算的 _layout.role_slices  →  注入到 role_config_with_layout
    →  RayWorkerGroup 读取 _bundle_slices[replica_idx]
    →  从 NodeBundle.local_accelerator_ids 取 CUDA_VISIBLE_DEVICES

跑法：
    /home/fluentllmenv/bin/python3.11 \
        omni_flow/deploy/launch/tests/test_layout_e2e_dry.py
"""

import os
import sys
import tempfile
import textwrap

_TEST_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _TEST_DIR)
from _loader import load_config_module  # noqa: E402

config_mod = load_config_module()


YAML_CASES = {
    "hunyuan_image3 v2 (TP=2)": """
        resources:
          resource_groups:
            - name: decode_group
              memory_manager:
                hbm_capacity_gb: [0,0]
                cpu_capacity_gb: 8
              roles:
                - name: llm
                  role_class: omni_flow.compute_flow.llm.sglang_backend.SglangBackend
                  resource: { replicas: 1, accelerator: 2 }
                - name: entry
                  role_class: omni_flow.examples.hunyuan_image3.entry.Entry
                  resource: { replicas: 1, cpu: 2 }
    """,
    "8 卡 4 副本 TP=2": """
        resources:
          resource_groups:
            - name: g
              roles:
                - name: llm
                  resource: { replicas: 4, accelerator: 2 }
    """,
    "flux co-locate (3 layer + entry)": """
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
}


def simulate(yaml_content: str, name: str) -> bool:
    f = tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False)
    f.write(textwrap.dedent(yaml_content))
    f.close()
    try:
        cfg = config_mod.parse_resource_config(f.name)
        print(f"\n{'=' * 72}\n{name}\n{'=' * 72}")
        for g in cfg["resources"]["resource_groups"]:
            layout = g["_layout"]
            print(f"  group='{g['name']}'")
            print(f"    PG  acc_total={layout['acc_total']} num_nodes={layout['num_nodes']} "
                  f"acc_per_node={layout['acc_per_node']} "
                  f"cpu_per_bundle={layout['cpu_per_bundle']}")

            # 模拟 launch._launch_one_role 的注入
            for role in g["roles"]:
                rname = role["name"]
                injected = dict(role)
                injected["_bundle_slices"] = layout["role_slices"][rname]
                injected["_layer"] = layout["role_layers"].get(rname, 0)

                spec = role["resource"]
                replicas = spec["replicas"]
                slices = injected["_bundle_slices"]
                # 模拟 RayWorkerGroup._init_workers 切片→CUDA_VISIBLE_DEVICES
                for rep_idx in range(replicas):
                    bundle_indices = list(slices[rep_idx])
                    bundles_info = [
                        (bidx, list(range(layout["acc_per_node"])))
                        for bidx in bundle_indices
                    ]
                    print(f"    role='{rname:15s}' replica={rep_idx} layer={injected['_layer']} "
                          f"world_size={len(bundle_indices)} bundles={bundles_info}")
        return True
    except Exception as e:
        print(f"\n[FAIL] {name}: {type(e).__name__}: {e}")
        return False
    finally:
        os.unlink(f.name)


def main() -> int:
    n_pass = sum(simulate(y, n) for n, y in YAML_CASES.items())
    print(f"\n{'=' * 72}")
    print(f"summary: {n_pass}/{len(YAML_CASES)} passed")
    print(f"{'=' * 72}")
    return 0 if n_pass == len(YAML_CASES) else 1


if __name__ == "__main__":
    sys.exit(main())
