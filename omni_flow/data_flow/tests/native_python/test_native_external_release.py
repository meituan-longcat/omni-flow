"""Original Host MM owners through startup-bound release/RPC receipts.

Run with a matching extension + daemon, as the other native Python probes do.
No mock Future or synthetic grant substitutes for physical release.
"""
import argparse
import asyncio
import gc
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import test_native_client as base
from test_native_grants import configure
from test_native_forward_handoff import make_parent


async def native_call(owner, method, **kwargs):
    from omni_flow.utils.native_runtime.asyncio import call_native
    return await call_native(getattr(owner, method + "_async"),
                             base.native.NativeCompletionPort, **kwargs)


def rpc_request(method, parameters):
    return SimpleNamespace(method=method, parameters=parameters,
        rpc_correlation=b"release0", rpc_stage_local=True,
        rid="external-release", http_worker_ipc=None)


class NativeExternalReleaseTest(unittest.TestCase):
    def test_host_retained_rank_selection_and_none_receipt(self):
        with base.kv_fixture() as (client, _):
            parent, slots = make_parent(client, "native-retained-release", declared_full=True)
            producer = client.forward_producer_guard(parent, slots, "cpu")

            async def scenario():
                await native_call(producer, "prepare")
                wire = producer.capabilities_json
                caps = json.loads(wire)
                await native_call(client, "prepare_retained_forward", capabilities=wire,
                    rank=0, ordinal=0, host=True, stream=0)
                release, _ = base.native.bind_external_release_endpoints(client, 0, "stage")
                self.assertTrue(release._sglang_rpc_node_local)
                self.assertEqual(release._sglang_native_completion_version, 1)
                # Pure invalid selection returns a settled native receipt and
                # leaves the actual original grant available to its compute.
                wrong_rank, _ = base.native.bind_external_release_endpoints(client, 1, "stage")
                with self.assertRaises(Exception) as caught:
                    await native_call(wrong_rank(capabilities=caps), "wait")
                self.assertNotIsInstance(caught.exception, base.native.NativeRpcUnconfirmed)
                malformed = dict(caps[0])
                del malformed["owner"]
                for invalid in (caps + caps, [dict(caps[0], request=0)], [malformed]):
                    with self.assertRaises(Exception) as caught:
                        await native_call(release(capabilities=invalid), "wait")
                    self.assertNotIsInstance(caught.exception, base.native.NativeRpcUnconfirmed)
                claim = client.claim_retained_forward(wire, 0, 0, True, 0)
                claim.finish()
                # Both native management operations retain the old None ABI;
                # finishing again follows the original Registry idempotence.
                self.assertIsNone(await native_call(release(capabilities=caps), "wait"))
                self.assertIsNone(await native_call(release(capabilities=caps), "wait"))
                await native_call(producer, "retire_private")
                await native_call(parent, "close")
                await native_call(client, "end_request_named", name="native-retained-release",
                                  session="native-retained-release", cancel=False)

            asyncio.run(asyncio.wait_for(scenario(), 15))
            health = base.call(client, "health")
            self.assertEqual(health["global_private_reserved_pages"], 0)
            self.assertEqual(health["global_private_quarantined_pages"], 0)

    def test_host_workspace_partial_fence_failure_joins_successful_sibling(self):
        import torch
        from omni_flow.data_flow.client.resources import DataFlowV2Resources
        with base.fixture(configure=configure) as (client, _):
            resources = DataFlowV2Resources(client,
                {"cpu": dict(weight="weights", tmp="cpu")}, model="release", revision="r1")
            request = client.begin_request("native-workspace-release")

            async def scenario():
                bundles = [json.loads(await native_call(resources._resources,
                    "prepare_external_outputs", request=request, names=[f"part-{i}"],
                    specs_json=json.dumps([dict(dtype="u8", shape=[32])]), device_name="cpu"))
                    for i in range(2)]
                caps = [bundle["capability"] for bundle in bundles]
                wire = json.dumps(caps)
                await native_call(client, "prepare_workspace_grants", capabilities=wire,
                    ordinal=0, host=True, stream=0)
                _, release = base.native.bind_external_release_endpoints(client, 0, "stage")

                # Actual native RPC completion consumer, with a singleton
                # original cohort (this does not claim any TP2 validation).
                settled = base.native.NativeRpcCompletions([0], 0)
                invalid = {"capabilities": caps}  # wrong operation keyword
                receipt = release(**invalid)
                with self.assertRaises(Exception) as caught:
                    await native_call(receipt, "wait")
                self.assertNotIsInstance(caught.exception, base.native.NativeRpcUnconfirmed)
                settled.submit(rpc_request("external_workspace_release", invalid), receipt)
                rows = settled.ready()
                self.assertEqual(len(rows), 1)
                order, _, success, message, stage = rows[0]
                self.assertFalse(success)
                self.assertTrue(message)
                self.assertIsNone(stage)
                settled.delivered(order)
                settled.close()

                # Two real imported grants; an escaped view blocks one physical
                # retirement. The other sibling must STILL finish before the
                # management receipt reports Unknown, and remain unclaimable.
                claims = [client.claim_workspace_grant(json.dumps(cap),
                    ordinal=0, host=True, stream=0) for cap in caps]
                grant = claims[0].grant
                view = torch.utils.dlpack.from_dlpack(grant.dlpack(
                    0, json.dumps(dict(dtype="u8", shape=[32]))))
                for claim in claims:
                    claim.finish()
                del claims
                failed = release(capabilities_by_consumer=[caps])
                with self.assertRaises(base.native.NativeRpcUnconfirmed):
                    await native_call(failed, "wait")
                queue = base.native.NativeRpcCompletions([0], 0)
                queue.submit(rpc_request("external_workspace_release",
                    dict(capabilities_by_consumer=[caps])), failed)
                with self.assertRaises(base.native.NativeRpcUnconfirmed):
                    queue.ready()
                # The poisoned original delivery queue must not ACK or remove
                # the failed receipt. Independently retry only original drain.
                with self.assertRaises(base.native.NativeRpcUnconfirmed):
                    queue.close()
                self.assertFalse(grant.closed)
                with self.assertRaises(Exception):
                    client.claim_workspace_grant(json.dumps(caps[1]),
                        ordinal=0, host=True, stream=0)
                del view
                gc.collect()
                self.assertIsNone(await native_call(
                    release(capabilities_by_consumer=[caps]), "wait"))
                self.assertTrue(grant.closed)
                for bundle in bundles:
                    await native_call(resources._resources, "release_external_outputs",
                                      bundle_json=json.dumps(bundle))
                await native_call(client, "end_request_named",
                                  name="native-workspace-release", cancel=False)

            asyncio.run(asyncio.wait_for(scenario(), 20))
            resources.close_resources()
            self.assertEqual(base.call(client, "health")["tmp_used_bytes"], 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--daemon", type=Path, required=True)
    args = parser.parse_args()
    base.native = base.load_extension(args.library.resolve(strict=True))
    base.daemon_binary = args.daemon.resolve(strict=True)
    unittest.main(argv=[__file__], verbosity=2)
