"""Rust control-flow fixtures used by compute and example integration tests."""
from __future__ import annotations

import asyncio
import contextlib
import io
from dataclasses import dataclass
from pathlib import Path

from omni_flow.control_flow.sdk.graph import compile_graph
from omni_flow.control_flow.sdk.graph import Dependency, StructuredGraph as Graph, GraphCallNode, GraphParser, InterfaceNode, LoadBalanceInfo
from omni_flow.control_flow.sdk.transport import Endpoint

ROOT = "entry.graph_call.run"


def dep(source, source_field, target):
    return Dependency(source=source, source_output=source_field, local_name=target)


def n(name):
    return f"worker.interface.{name}"


def iface(name, *groups, abc=None, slb=False):
    return InterfaceNode(
        role="worker", interface_name=name,
        inputs_or=[list(group) for group in groups],
        activate_by_count=dict(abc or {}),
        load_balance=LoadBalanceInfo("SessionLoadBalance", {"keep_sequential_order": True}) if slb else None,
    )


def make_plan(*interfaces, waits=(), finishes=()):
    marker = 'Placeholder(name="request")'
    call = GraphCallNode(
        role="entry", call_name="run",
        inputs_or=[[Dependency(source=marker, local_name=marker)]],
        wait_outputs_or=[list(group) for group in waits],
        finish_flags_or=[list(group) for group in finishes],
    )
    return compile_graph(Graph(
        roles=["entry", "worker"],
        interface_nodes={item.full_name: item for item in interfaces},
        graph_call_nodes={call.full_name: call}, all_nodes=[call, *interfaces],
    ))



def _join_output():
    return {
        "input_start_len": 0,
        "joined_input_ids": [11, 12, 13],
        "joined_hash_ids": ["hash-0", "hash-1"],
        "joined_emb": ["ext-0", "ext-1"],
        "joined_modality_mask": [True, True, False],
        "prefill_len": 3,
        "max_new_tokens": 4,
    }


async def _assert_request_resources_released(engine, transport, request, context):
    from omni_flow.utils.native_runtime.asyncio import wrap_future
    await asyncio.wait_for(wrap_future(context._native.wait_cleanup_completed()), 1.0)
    assert request not in engine._contexts
    assert not any(key[0] == request for key in transport.handlers._handlers)
    assert request not in transport.handlers._graphs
    assert not any(key[0] == request for key in transport.handlers._bootstraps)
    assert transport.inflight_count(request) == 0
    assert transport.pending_ids() == ()
    # Native state, rather than Python actor Tasks, owns runtime retention.
    snapshot = engine._native.snapshot()
    assert snapshot["runtime_count"] > 0
    assert snapshot["contexts"] == snapshot["active_activations"] == 0
    assert snapshot["open_leases"] == snapshot["pending_work"] == 0
    assert not any(snapshot["cleanup_indexes"].values())
    for node in context._native.coordinator_nodes():
        runtime = context._native.coordinator_runtime(node)
        assert not runtime.retains_request_data(request)


class Request:
    def __init__(self, value):
        self.value = value

    async def json(self):
        return self.value


class Network:
    def __init__(self):
        self.servers = {}
        self.calls = []
        self.wires = []
        self.mutate_reply = None

    async def send(self, host, port, path, json_data, ipc_path):
        self.calls.append((host, port, path, ipc_path))
        self.wires.append(json_data)
        response = await self.servers[port].routes[path](Request(json_data))
        return self.mutate_reply(response) if self.mutate_reply else response


class Server:
    def __init__(self, network, port):
        self.network = network
        self.port = port
        self.routes = {}
        network.servers[port] = self

    def register_route(self, path, handler, run_in_worker=False, **kwargs):
        self.routes[path] = handler

    async def send_request(self, *, host, port, path, json_data, ipc_path=None, **kwargs):
        return await self.network.send(host, port, path, json_data, ipc_path)


class Resolver:
    def __init__(self, endpoints):
        self.endpoints = endpoints
        self.calls = []

    async def resolve_candidate(self, request, node_key, ordinal):
        self.calls.append((request, node_key, ordinal))
        return self.endpoints[node_key]


@dataclass(frozen=True)
class RouteInstall:
    endpoint: Endpoint
    cancelled: bool = False


class DirectInstaller:
    async def install_route(self, request, route, candidate):
        return RouteInstall(candidate)
