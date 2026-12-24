"""Cross-extension native load sampling against a private MM and Redis."""
import argparse
import gc
import importlib.util
import json
from pathlib import Path
import time
import unittest

import test_native_client as base

control = None
if base.native is not None:
    from omni_flow.control_flow import native as _control_native
    control = _control_native()
cuda = False


class NativeLoadTest(unittest.TestCase):
    def test_two_gpu_dps_report_independent_capacities(self):
        if not cuda:
            self.skipTest("enabled by --cuda")
        self.check_model_load(True)

    def test_two_host_dps_use_declared_scope_before_first_request(self):
        self.check_model_load(False)

    def check_model_load(self, devices):
        with base.kv_fixture() as (client, config):
            models, handles = [], []
            observer = base.native.Client(config['socket'])
            observer.configure_load_models([('kv', 'r')])
            registry = None
            try:
                for dp, count in enumerate((7, 13)):
                    resource = dict(name='dp-load', parameter='kv', revision='r',
                                    schema='u8', layout='kv', components=[])
                    model = client.model_pools(json.dumps(dict(resource=resource, data_parallel_rank=dp)))
                    models.append(model)
                    layout = dict(version=2, sub_axes=[['k']], slice_axes=[['0']],
                                  tensor=dict(page_size=1, mid_shape=[], post_shape=[2], dtype='u8',
                                              dummy_prefix_rows=0, sliding_window=None), codec=dict(kind='l1_block'))
                    handles.append(model.add_component(json.dumps(dict(resource_group=dict(group_id='full', kind='token_pages', same_slots=False), layout=layout, canonical_layout=layout,
                        page_count=count, device=dp if devices else None))))
                    base.seal_model(model)
                registry = control.NativeServiceRegistry(dict(role_name='worker', ip='127.0.0.1',
                    port=29305, dp_size=2, redis_url=base.fixture_redis_url(config),
                    heartbeat_interval=10.0, boot_id='declared-dp', memory_manager_ipc_path=config['socket']))
                registry.bind_load_source(control.RoleAdmission(10, -1, False),
                    observer.export_native_service(), dict(source='auto'))
                registry.start()
                deadline = time.monotonic() + 5
                report = None
                while time.monotonic() < deadline:
                    meta = registry.get_role_meta('worker')
                    report = meta.load if meta else None
                    if report:
                        break
                    time.sleep(0.01)
                self.assertIsNotNone(report, 'registered DP pools were not reported at startup')
                self.assertNotEqual(handles[0].pool, handles[1].pool)
                for dp, count in enumerate((7, 13)):
                    row = report['dp'][str(dp)]
                    self.assertEqual(row['running_requests'], 0)
                    self.assertEqual(set(row['resources']), {handles[dp].pool})
                    pool = row['resources'][handles[dp].pool]
                    self.assertEqual(pool['load_scope'], dict(kind='data_parallel', index=dp))
                    self.assertEqual(pool['load']['capacity'], count)
                if devices:
                    # Another service can use the same logical KV parameter on
                    # another GPU in this MM. Visibility must not merge them.
                    observer.configure_load_models([('kv', 'r')], devices=[0])
                    previous = report['sequence']
                    deadline = time.monotonic() + 5
                    while time.monotonic() < deadline:
                        report = registry.get_role_meta('worker').load
                        if report['sequence'] > previous and not report['dp']['1']['resources']:
                            break
                        time.sleep(0.01)
                    self.assertEqual(set(report['dp']['0']['resources']), {handles[0].pool})
                    self.assertEqual(report['dp']['1']['resources'], {})
                for handle in handles:
                    handle.close()
                handles.clear()
                gc.collect()
                for model in models:
                    self.assertTrue(model.retire())
                    model.close()
                models.clear()
                previous = report['sequence']
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline:
                    report = registry.get_role_meta('worker').load
                    if report['sequence'] > previous and all(not dp['resources'] for dp in report['dp'].values()):
                        break
                    time.sleep(0.01)
                self.assertTrue(all(not dp['resources'] for dp in report['dp'].values()),
                                'retired worker pools must disappear from observer reports')
            finally:
                if registry is not None:
                    registry.stop()
                for handle in handles:
                    handle.close()
                handles.clear()
                gc.collect()
                for model in models:
                    model.close()
                observer.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--control-library', type=Path, required=True)
    parser.add_argument('--daemon', type=Path, required=True)
    parser.add_argument('--cuda', action='store_true')
    args = parser.parse_args()
    base.native = base.load_extension(args.library)
    base.daemon_binary = args.daemon
    spec = importlib.util.spec_from_file_location('omni_flow.control_flow._native', args.control_library)
    control = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(control)
    cuda = args.cuda
    unittest.main(argv=[__file__], verbosity=2)
