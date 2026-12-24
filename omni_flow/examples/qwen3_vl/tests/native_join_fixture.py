"""Real CPU MM and native prompt assembly; only the numerical engine is a fixture."""
from contextlib import contextmanager
import asyncio
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import msgpack
import torch
import zmq

from omni_flow.examples.qwen3_vl.role_impl.sglang_backend import Qwen3VLSglangBackend
from omni_flow.examples.qwen3_vl.role_impl.request_inputs import MROPE_POSITIONS_KEY
from omni_flow.examples.qwen3_vl.role_impl.vision_encoder import DEEPSTACK_EMBEDS_KEY

SUPPORT = Path(__file__).resolve().parents[3] / "data_flow/tests/native_python"
sys.path.insert(0, str(SUPPORT))
import test_native_client as base
from test_native_prepared_outputs import configure as output_pools
from test_native_sequence_generate import query
from native_service_probe import calls
from omni_flow.utils.native_runtime.zmq_rpc import NativeRpcSocket


def tensor(value, dtype="torch.int64"):
    value = torch.as_tensor(value)
    return {"__omni_transport_adapter_v1__": "omni.allocation-info/v1", "value": dict(
        shape=list(value.shape), dtype=dtype, device="cpu", is_tensor=True, value=value.tolist())}


@contextmanager
def native_join(tmp_path, *, previous=None, output_slots=64, devices=None, backend=None, direct_fields=None, context_len=64, with_history=False):
    """Freeze the actual backend hook and feed graph inputs through native assembly."""
    def configure(config):
        output_pools(config)
        config["metadata_domain"] = "qwen-vl-native-join-fixture"
        config["pools"][-1]["slots"] = output_slots
        if direct_fields is not None:
            config["registration"]["max_resources"] += len(direct_fields)
            config["registration"]["max_pools"] += len(direct_fields)
    with base.kv_fixture(configure=configure) as (client, _):
        numeric = query(client, "begin_request", name="request", session="session")
        resources = client.resources(json.dumps(dict(model="fixture", revision="v1",
            devices=devices if devices is not None else {"cpu": dict(weight="cpu", tmp="prepared_outputs")})))
        fields = [dict(name=MROPE_POSITIONS_KEY, dtype="i64", post_shape=[3]),
                  dict(name=DEEPSTACK_EMBEDS_KEY, dtype="f32", post_shape=[12]),
                  dict(name="input_embs", dtype="f32", post_shape=[4])]
        fields = fields if direct_fields is None else direct_fields
        provider = None
        if previous is not None or with_history:
            binding = json.loads(client.register_history(numeric, json.dumps(dict(
                parameter="history", revision="v1", page_size=4, pages=(context_len + 3) // 4,
                input_field="ids", hash_field="hashes", fields=[
                    dict(name="ids", dtype="i64", post_shape=[1]),
                    dict(name="hashes", dtype="u64", post_shape=[1]), *fields]))))
            provider = client.sequence(json.dumps(dict(resource=binding["resource"], fields=binding["fields"],
                page_size=4, kv_page_size=4, max_rows=context_len, input_field="ids", hash_field="hashes",
                kv=None, participants=[], mode="autoregressive", role=None, ipc=None)))
        if previous is not None:
            inputs = {"ids": torch.tensor([[1]]), "hashes": torch.tensor([[1]], dtype=torch.uint64),
                      MROPE_POSITIONS_KEY: previous, DEEPSTACK_EMBEDS_KEY: torch.zeros(1, 12),
                      "input_embs": torch.zeros(1, 4)}
            seed = query(client, "begin_request", name="seed", session="session")
            lease = query(provider, "prepare", session="session", request=seed,
                          budget=0, inputs=inputs)
            receipt = query(lease, "publish", history_start=1, kv_end=0, finalized=False)
            query(receipt, "result")
            query(lease, "close")
            query(client, "end_request_named", name="seed", session="session")
        if backend is None:
            backend = object.__new__(Qwen3VLSglangBackend)
            backend._has_history_info = previous is not None
            backend.model_config = dict(image_token_id=10, video_token_id=11, vision_start_token_id=12,
                                        vision_config=dict(spatial_merge_size=2))
            backend.all_cache_info = ((DEEPSTACK_EMBEDS_KEY, torch.float32, 12),)
        prompt_hook = backend._native_prompt_hook()
        declaration, hook = prompt_hook if prompt_hook is not None else (None, None)
        config = dict(vocab_size=256, context_len=context_len, service="fixture", device="cpu",
            pp=1, tp=1, io_workers=1, output_fields=[], direct_inputs=fields)
        if declaration is not None:
            config["prompt_hook"] = declaration
        # Match LlmBackend's schema declaration, including callers with no
        # model position hook. Empty facets remain an explicit sparse layout.
        if any(field["name"] == "input_embs" for field in fields):
            config["prompt_embedding_field"] = "input_embs"
        if direct_fields is None:
            config["history_defaults"] = {DEEPSTACK_EMBEDS_KEY: 0, "input_embs": 0}
        context = zmq.Context()
        rpc_socket = context.socket(zmq.DEALER)
        rpc_socket.bind("inproc://vl-native-join")
        rpc = NativeRpcSocket(base.native, rpc_socket)
        admission = base.native.NativeGenerateAdmission()
        admission.bind_transport("ipc://" + str(tmp_path / "in"), "ipc://" + str(tmp_path / "out"), 4, True, 1)
        incoming, outgoing = context.socket(zmq.PULL), context.socket(zmq.PUSH)
        incoming.connect("ipc://" + str(tmp_path / "in"))
        outgoing.connect("ipc://" + str(tmp_path / "out"))
        state = base.native.NativeSequenceProviderState()
        service, cancellation = admission.history_generate_service(client, provider, state,
            base.native.NativePublicationRegistry(), resources, json.dumps(config), rpc._actor, prompt_hook=hook)
        def call(command, **body):
            return json.loads(calls(service, [json.dumps(dict(protocol="omni.graph.forward.v2",
                body=dict(command=command, **body))).encode()])[0])
        class Join:
            operation = None
            packet = None
            def open(self, groups):
                if isinstance(groups, dict):
                    value = dict(kind="mapping", value=dict(groups, only_prefill=True))
                else:
                    value = dict(kind="grouped", value=dict(extras=dict(only_prefill=True), groups=groups))
                # This numerical fixture validates admitted prompt bytes. It
                # has no model feedback implementation for a sampled row.
                opened = call("open", input=value, invocation=dict(
                    request=dict(session_id="session", gc_id="request"),
                    config=dict(as_llm_prefill=True)))
                assert opened["response"] == "opened", opened
                self.operation = opened["operation"]
            def receive(self):
                assert incoming.poll(5000), call("join", operation=self.operation)
                self.packet = msgpack.unpackb(incoming.recv(), raw=False)
                options = self.packet[54] if len(self.packet) > 54 else None
                return (options or {}).get("omni_flow", {})
            @contextmanager
            def fields(self):
                flow = self.packet[54]["omni_flow"]
                from omni_flow.data_flow.client.forward.inputs import prepare_request_input_views_steps, close_request_input_views_steps
                from omni_flow.utils.native_runtime.calls import run_async
                manager, info = SimpleNamespace(_native_client=client), {}
                values, _ = asyncio.run(run_async(prepare_request_input_views_steps(
                    manager, flow["native_input_views"], 0, info), base.native))
                try:
                    yield values
                finally:
                    for value in values.values():
                        if isinstance(value, dict):
                            value.clear()
                    values.clear()
                    asyncio.run(run_async(close_request_input_views_steps(manager, info), base.native))
            @contextmanager
            def field(self, name):
                with self.fields() as values:
                    yield values[name]
            def wait_capacity(self):
                deadline = time.monotonic() + 5
                while True:
                    try:
                        operations = json.loads(query(client, "call_json", request=json.dumps(dict(
                            method="transfer", request=dict(operation="poll_request",
                                owner=base.owner(client), request=numeric)))))["operations"]
                    except base.native.NativeNotFound:
                        operations = []
                    assert incoming.poll(0) == 0, "scheduler admitted while its shared pool was full"
                    if any(item["status"]["state"] == "waiting_capacity" for item in operations):
                        return
                    assert time.monotonic() < deadline, operations
                    time.sleep(.01)
            def join(self):
                return call("join", operation=self.operation)
            def cancel(self):
                return call("cancel", operation=self.operation)
        join = Join()
        join.client, join.resources, join.numeric, join.incoming = client, resources, numeric, incoming
        try:
            yield join
        finally:
            if join.operation is not None:
                if join.packet is not None:
                    response = [None] * 37
                    response[:2] = ["BatchTokenIDOutput", ["request"]]
                    response[3] = [dict(type="length", length=0)]
                    response[4] = msgpack.ExtType(1, bytes([0, 0, 0, 2, 0xa1, 105]))
                    response[5] = [0, 0]
                    response[7], response[8] = [0], [0]
                    response[35], response[36] = [(len(join.packet[4].data) - 6) // 8], [0]
                    outgoing.send(msgpack.packb(response))
                    while True:
                        frame = call("next", operation=join.operation)
                        if frame["response"] == "end": break
                        call("ack", operation=join.operation, sequence=frame["sequence"])
                else:
                    join.cancel()
                completed = call("join", operation=join.operation)
                if join.packet is not None:
                    assert completed == dict(response="joined", error=None), completed
                call("retire", operation=join.operation)
            release = admission.release_service()
            def release_call(command, **body):
                return json.loads(calls(release, [json.dumps(dict(protocol="omni.compute.release.v1",
                    body=dict(command=command, **body))).encode()])[0])
            ticket = release_call("begin", session="session", request="request")["ticket"]
            release_call("complete", ticket=ticket)
            query(resources, "release_tmp", request=numeric, streams_json="{}")
            assert json.loads(query(client, "call_json", request=json.dumps(dict(
                method="health"))))["tmp_used_bytes"] == 0
            assert state.handles_snapshot() == {}
            query(client, "end_request_named", name="request", session="session", cancel=True)
            query(admission, "close")
            rpc.close()
            incoming.close(0); outgoing.close(0); context.term()
