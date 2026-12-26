"""EntryImpl —— entry 角色专用基类（派生自 RoleImpl）。

从 RoleImpl 抽出 entry 才用到的能力，收敛 entry 样板：

1. **构造封装**：统一 ``super().__init__(name="entry", ...)`` + ``start()`` +
   创建对外 ``outer_http_server``（HttpServer），按 ``WEBUI_API`` 注册标准 OpenAI
   路由，并挂载 ``mount_timeline_http`` 后启动。

2. **timeline 采集侧 / 对外公开**（从 RoleImpl 搬入）：``collect_timeline`` /
   ``profile_cluster`` / ``mount_timeline_http``——entry 向全集群 broadcast 拉快照、
   对外挂 timeline HTTP。
   注意边界：timeline **提供侧**（``_handle_timeline_dump`` / ``_handle_timeline_ctrl``
   zmq handler）与**采集**（``record`` / ``on_inbound_arrive``）仍在 RoleImpl——
   每个 worker 都必须能提供自己的 timeline，collect 才拉得到。

3. 推理 HTTP/graph 编排、输出物理完成和媒体转换由 Rust owner 直接执行。
   Python 仅声明启动绑定；旧运行时编排入口明确报错。
"""

from __future__ import annotations

import inspect
import json
import logging
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import yaml
from omni_flow.compute_flow.entry.http_adapter import web
from omni_flow.compute_flow.defaults import (
    DEFAULT_OUTER_HTTP_HOST as _DEFAULT_OUTER_HTTP_HOST,
    DEFAULT_OUTER_HTTP_PORT as _DEFAULT_OUTER_HTTP_PORT,
    DEFAULT_TTS_HTTP_HOST as _DEFAULT_TTS_HTTP_HOST,
    DEFAULT_TTS_HTTP_PORT as _DEFAULT_TTS_HTTP_PORT,
    DEFAULT_TTS_SAMPLE_RATE as _DEFAULT_TTS_SAMPLE_RATE,
)

from omni_flow.compute_flow.entry.preprocess.runtime import EntryRequestParsingMixin
from omni_flow.compute_flow.entry.stream_protocol import (
    output_token_delta_count,
)
from omni_flow.compute_flow.entry.terminal import GraphHttpTerminalPolicy
from omni_flow.control_flow.sdk.role_results import GraphCallResult
from omni_flow.control_flow.sdk.role import RoleImpl
from omni_flow.control_flow.sdk import timeline_collector as collector
from omni_flow.compute_flow.entry.http_adapter import HttpServer

logger = logging.getLogger(__name__)

_OPENAI_GRAPH_INPUT_FIELDS = frozenset(
    {
        "task", "mode", "height", "width", "video_height", "video_width",
        "num_inference_steps", "steps", "seed", "num_frames", "fps",
        "resolution", "guidance_scale", "negative_prompt", "flow_shift",
        "domain_name", "domain_id", "action", "action_chunk_size",
        "raw_action_dim", "model_variant", "cfg_text_scale", "cfg_img_scale",
        "cfg_vit_scale", "cfg_interval", "cfg_renorm_min", "cfg_renorm_type",
        "timestep_shift", "think", "state", "unnorm_key", "reset", "inference",
        "language", "return_timestamps", "timestamp_granularities",
        "modalities", "audio", "enable_thinking", "chat_template_kwargs",
    }
)

_WEBUI_FORBIDDEN_REALTIME_FIELDS = frozenset(
    {
        "instructions",
        "allow_instruction_override",
        "prefill",
        "sampling_params",
    }
)
_WEBUI_FORBIDDEN_VIDEO_POLICY_FIELDS = frozenset(
    {
        "provider",
        "strategy",
        "max_buffered_frames",
        "max_frames_per_turn",
        "pre_roll_ms",
        "similarity_threshold",
    }
)
_WEBUI_FORBIDDEN_SERVER_VAD_FIELDS = frozenset(
    {
        "provider",
        "strategy",
        "options",
        "threshold",
        "negative_threshold",
        "min_speech_ms",
        "min_silence_ms",
        "pre_roll_ms",
        "max_segment_ms",
        "onnx",
    }
)



class _AdministrativeHttpRoutes:
    """Narrow startup registrar for existing timeline/profile routes."""
    def __init__(self, server):
        object.__setattr__(self, "_server", server)
    def register_route(self, method, path, handler):
        self._server.register_administrative_route(method, path, handler)
    def __getattr__(self, name):
        return getattr(self._server, name)
    def __setattr__(self, name, value):
        setattr(self._server, name, value)


class EntryImpl(EntryRequestParsingMixin, RoleImpl):
    """entry 角色基类。业务 entry ``class Entry(EntryImpl)`` 派生，实现
    原生 HTTP 声明；推理运行时不接受 Python handler 或回调。"""

    # Native realtime assets and their deployed loader dependencies must reach
    # workers on an existing Ray cluster before extension imports. Explicit
    # role environment/configuration still overrides these driver declarations.
    worker_environment = ('OMNI_FLOW_REALTIME_MEDIA_MANIFEST', 'LD_LIBRARY_PATH')

    WEBUI_CONFIG_PATH: Optional[str] = None
    WEBUI_API: str = "openai_chat"
    GRAPH_HTTP_TEXT_OUTPUT_KEY: str = "output_text"
    GRAPH_HTTP_INTERRUPT_NAME: str = "interrupt_or_abort"
    GRAPH_HTTP_CANCEL_REASONS = frozenset({"user_interrupt", "user_cancel"})
    GRAPH_HTTP_TERMINAL_POLICIES: Mapping[str, GraphHttpTerminalPolicy] = {}
    # Graph adapters can preserve structured result metadata alongside media.
    # Both native and Python HTTP routes use the same explicit field contract.
    OPENAI_CHAT_EXTENSION_FIELDS = ("audio", "video_event", "video_started", "camera_ack")
    # Optional admission budgets shared by all native HTTP routes of this Entry.
    # Graph ownership/cancellation and physical drain still belong to Control Flow.
    GRAPH_HTTP_REQUEST_LIMITS = {}
    GRAPH_HTTP_PLAYBACK = None
    GRAPH_HTTP_PCM_OUTPUT = None
    GRAPH_HTTP_MEDIA_TYPES = None
    SERVER_REGISTER_QUERY_INTERVAL: Optional[float] = None
    ENTRY_HOST_ENV: Optional[str] = None
    ENTRY_PORT_ENV: Optional[str] = None
    DEFAULT_OUTER_HTTP_HOST: str = _DEFAULT_OUTER_HTTP_HOST
    DEFAULT_OUTER_HTTP_PORT: int = _DEFAULT_OUTER_HTTP_PORT
    # Default policy when model tool-call output is malformed or truncated:
    # "error" (fail-closed) or "fallback_text" (degrade to plain text).
    # Can also be overridden via role config `tool_parse_failure_mode` or per-graph
    # `OUTPUT_PROTOCOLS` / `GRAPH_RESULTS`.
    TOOL_PARSE_FAILURE_MODE: str = "error"

    def __init__(
        self,
        graph_path: str,
        config: Optional[Dict[str, Any]] = None,
        *,
        outer_http_host: Optional[str] = None,
        outer_http_port: Optional[int] = None,
        auto_start_outer_http: bool = True,
        mount_timeline: bool = True,
        outer_http_server: Any = None,
        **kwargs,
    ):
        """构造 entry。

        - ``name`` 默认是 "entry"；复用本类的前端可显式传入图中的角色名。
        - ``auto_start_outer_http``：True 时自动建 outer_http_server、注册标准
          OpenAI 路由、可选 mount timeline、启动。若子类想自己完全掌控 http，
          可传 False 后自建。
        - ``mount_timeline``：是否把 timeline HTTP 挂到 outer_http_server。
        """
        from omni_flow.utils.startup import startup_gc_enabled
        self._startup_gc_enabled = startup_gc_enabled(config or {})
        self._startup_gc_configured = False
        self._entry_playback = None
        self._playback_registry()
        if self.SERVER_REGISTER_QUERY_INTERVAL is not None:
            kwargs.setdefault(
                "server_register_query_interval",
                self.SERVER_REGISTER_QUERY_INTERVAL,
            )
        # Entry is a facade, not necessarily the graph role named ``entry``.
        # Script-backed frontends (for example the Triton Python backend) reuse
        # Entry's HTTP handling while registering under their own graph role.
        name = kwargs.pop("name", "entry")
        super().__init__(name=name, graph_path=graph_path, config=config, **kwargs)
        self.webui_config = self._load_webui_config()
        # 与旧业务 entry 一致：构造即 start（拉起框架 http / 服务发现 / runtime）。
        self.start()
        from .output_codec import initialize_output_codecs
        initialize_output_codecs(self)

        self.outer_http_server = outer_http_server
        if auto_start_outer_http:
            self.start_outer_http(
                outer_http_host=outer_http_host,
                outer_http_port=outer_http_port,
                mount_timeline=mount_timeline,
            )

    def start_outer_http(
        self,
        *,
        outer_http_host: Optional[str] = None,
        outer_http_port: Optional[int] = None,
        mount_timeline: bool = True,
        mount_models: bool = True,
        extra_routes: Sequence[Tuple[str, str, Callable[..., Any]]] = (),
    ) -> None:
        """Start the shared Entry HTTP surface after subclass initialization.

        Model-specific entries can delay listening until local preprocessors
        are ready and add protocol adapters without duplicating the common
        request, WebUI, timeline, profile, and trace route setup. Public
        inference routes use OpenAI-compatible protocol adapters.
        """
        default_host = (
            self.DEFAULT_OUTER_HTTP_HOST if outer_http_host is None else outer_http_host
        )
        default_port = (
            self.DEFAULT_OUTER_HTTP_PORT if outer_http_port is None else outer_http_port
        )
        bind_host, bind_port = self.resolve_entry_bind(
            default_host=default_host,
            default_port=default_port,
            host_env=self.ENTRY_HOST_ENV,
            port_env=self.ENTRY_PORT_ENV,
        )
        if self.outer_http_server is None:
            self.outer_http_server = HttpServer(host=bind_host, port=bind_port, loop=self.http_server.worker_loop)
        self._configure_version_readiness_gate(self.outer_http_server)
        set_health_provider = getattr(self.outer_http_server, "set_health_provider", None)
        if callable(set_health_provider):
            set_health_provider(self.health_snapshot)
        set_liveness_provider = getattr(self.outer_http_server, "set_liveness_provider", None)
        if callable(set_liveness_provider):
            set_liveness_provider(self._local_health_snapshot)
        self.outer_http_server.require_native_inference_routes()
        # Explicit additional Entry routes are inference declarations. Administrative
        # builtins are registered separately below; no path/model guessing is used.
        for method, path, handler in extra_routes:
            self._require_native_inference_handler(method, path, handler)
        self.mount_webui_http(self.outer_http_server, mount_models=mount_models)
        extra_paths = {path for _method, path, _handler in extra_routes}
        if self.WEBUI_API in {"openai_chat", "openai_audio_transcriptions"} and "/v1/chat/completions" not in extra_paths:
            from inspect import getattr_static
            from .native_route import PreparedChatHttpRoute, RustHttpRoute
            declared_chat = getattr_static(self, "_handle_openai_chat", None)
            chat_handler = (
                self._handle_openai_chat
                if isinstance(declared_chat, (PreparedChatHttpRoute, RustHttpRoute))
                else self._native_graph_http_route("openai_chat", self._handle_openai_chat)
            )
            self.outer_http_server.register_route("POST", "/v1/chat/completions", chat_handler)
        if (
            self.WEBUI_API == "openai_audio_transcriptions"
            and "/v1/audio/transcriptions" not in extra_paths
        ):
            self.outer_http_server.register_route(
                "POST", "/v1/audio/transcriptions", self._native_graph_http_route("openai_transcription", self._handle_openai_transcription)
            )
        for method, path, handler in extra_routes:
            self.outer_http_server.register_route(method, path, handler)
        if mount_timeline:
            self.mount_observability_http(self.outer_http_server)
        if not self._startup_gc_configured:
            from omni_flow.utils.startup import freeze_startup_heap
            counts = freeze_startup_heap(self._startup_gc_enabled)
            self._startup_gc_configured = True
            if counts is not None:
                logger.info(
                    "[Entry.gc] lifetime=process reason=startup "
                    "frozen_before=%d frozen_after=%d", *counts,
                )
        self.outer_http_server.start()
        self._start_version_readiness_watcher()
        logger.info(
            "[EntryImpl] outer http listening on %s:%s "
            "(override with OMNI_FLOW_ENTRY_HOST/OMNI_FLOW_ENTRY_PORT)",
            bind_host,
            bind_port,
        )

    def _configure_version_readiness_gate(self, http_server: Any) -> None:
        """Install a native HTTP readiness gate whenever Entry belongs to a versioned deployment."""
        reg = getattr(self, "server_register", None)
        native_reg = getattr(reg, "_native", reg)
        service_version = getattr(native_reg, "service_version", None)
        if service_version is None or getattr(http_server, "readiness_gate", None) is not None:
            return
        import secrets
        from omni_flow.control_flow import native

        gate = native().NativeHttpReadinessGate("X-Omni-Version-Probe", secrets.token_hex(16))
        http_server.readiness_gate = gate
        self._version_readiness_gate = gate
        self._version_readiness_stop = None
        self._version_readiness_thread = None
        self._version_readiness_cache = (0.0, None)
        self._version_last_good_ready_ts = 0.0
        self._version_last_good_readiness = None
        self._version_entry_offlined = False
        self._version_registry_stopped = False

    def _start_version_readiness_watcher(self) -> None:
        gate = getattr(self, "_version_readiness_gate", None)
        if gate is None:
            return
        import threading

        stop_event = threading.Event()
        self._version_readiness_stop = stop_event

        def _watch() -> None:
            while not stop_event.is_set():
                state = None
                try:
                    snap = self.health_snapshot()
                    state = snap.get("version_state") if isinstance(snap, Mapping) else None
                except Exception:
                    pass
                if state == "retired" and getattr(self, "_version_registry_stopped", False):
                    break
                interval = 0.25 if state in (None, "starting") else 1.0
                stop_event.wait(interval)

        watcher = threading.Thread(
            target=_watch,
            name=f"omni-entry-version-readiness-{self.name}",
            daemon=True,
        )
        self._version_readiness_thread = watcher
        watcher.start()

    def _stop_version_readiness_watcher(self) -> None:
        stop_event = getattr(self, "_version_readiness_stop", None)
        if stop_event is not None:
            stop_event.set()
        watcher = getattr(self, "_version_readiness_thread", None)
        if watcher is not None and watcher.is_alive():
            watcher.join(timeout=2.0)
        self._version_readiness_thread = None

    def health_snapshot(self):
        import time
        snapshot = super().health_snapshot()
        reg = getattr(self, "server_register", None)
        native_reg = getattr(reg, "_native", reg)
        service_version = getattr(native_reg, "service_version", None)
        evaluator = getattr(native_reg, "evaluate_version_readiness", None)
        if service_version is None or not callable(evaluator):
            return snapshot
        now = time.monotonic()
        cached_ts, cached_val = getattr(self, "_version_readiness_cache", (0.0, None))
        cached_state = cached_val.get("state") if isinstance(cached_val, Mapping) else None
        cache_ttl = 0.25 if cached_state in (None, "starting") else 0.75
        readiness = cached_val
        if readiness is None or (now - cached_ts) >= cache_ttl:
            try:
                readiness = evaluator()
                if isinstance(readiness, Mapping) and readiness.get("ready_for_traffic") is True:
                    self._version_last_good_ready_ts = now
                    self._version_last_good_readiness = dict(readiness)
                elif isinstance(readiness, Mapping) and readiness.get("state") in ("draining", "retired"):
                    self._version_last_good_ready_ts = 0.0
                    self._version_last_good_readiness = None
            except Exception as error:
                # Preserve already-ready Entry availability across brief Redis Sentinel
                # failover windows (up to 15s); keep Starting versions strictly fail-closed.
                last_good_ts = float(getattr(self, "_version_last_good_ready_ts", 0.0) or 0.0)
                last_good = getattr(self, "_version_last_good_readiness", None)
                if isinstance(last_good, Mapping) and last_good_ts > 0.0 and (now - last_good_ts) < 15.0:
                    readiness = dict(last_good)
                    readiness["transient_redis_error"] = str(error)
                else:
                    readiness = {
                        "version": int(service_version),
                        "state": "unknown",
                        "ready_for_traffic": False,
                        "role_counts": {},
                        "missing_roles": ["version_registry_error"],
                        "error": str(error),
                    }
            self._version_readiness_cache = (now, readiness)
        snapshot["service_version"] = int(service_version)
        if isinstance(readiness, Mapping):
            version_ready = bool(readiness.get("ready_for_traffic", False))
            snapshot["version_state"] = readiness.get("state")
            snapshot["version_role_counts"] = dict(readiness.get("role_counts") or {})
            snapshot["version_missing_roles"] = list(readiness.get("missing_roles") or [])
            snapshot["ready"] = bool(snapshot.get("ready", False)) and version_ready
            if not version_ready and not snapshot.get("health_detail"):
                missing = snapshot["version_missing_roles"]
                snapshot["health_detail"] = (
                    f"version {service_version} state={snapshot['version_state']} missing={missing}"
                )
        gate = getattr(self, "_version_readiness_gate", None)
        if gate is not None:
            gate.ready = bool(snapshot.get("ready", False))
        version_state = snapshot.get("version_state")
        if version_state in ("draining", "retired") and not getattr(self, "_version_entry_offlined", False):
            self._version_entry_offlined = True
            logger.warning(
                "[EntryImpl] service_version=%s transitioned to state=%s (missing=%s); taking Entry offline",
                service_version,
                version_state,
                snapshot.get("version_missing_roles") or [],
            )
            set_status = getattr(native_reg, "set_status", None)
            heartbeat = getattr(native_reg, "heartbeat", None)
            if callable(set_status):
                try:
                    set_status("draining")
                except Exception:
                    pass
            if callable(heartbeat):
                try:
                    heartbeat()
                except Exception:
                    pass
        if version_state == "retired" and not getattr(self, "_version_registry_stopped", False):
            admission = getattr(self, "_admission", None)
            active_reqs = int(getattr(admission, "active_request_count", 0) or 0)
            if active_reqs == 0:
                self._version_registry_stopped = True
                stop_reg = getattr(native_reg, "stop", None)
                if callable(stop_reg):
                    try:
                        stop_reg()
                    except Exception:
                        pass
        return snapshot

    def _native_graph_http_route(self, protocol, fallback, *, prepare=None, materialize=None, chat_options=None):
        """Freeze actual native inference bindings; reject derived Python runtime."""
        chat_options = {**(self.config.get("chat_options") or {}), **(chat_options or {})}
        if self.GRAPH_HTTP_PCM_OUTPUT is not None:
            chat_options.setdefault("pcm_output", dict(self.GRAPH_HTTP_PCM_OUTPUT))
        chat_options.setdefault("extension_fields", list(self.OPENAI_CHAT_EXTENSION_FIELDS))
        chat_options.setdefault("tool_parse_failure_mode", self.tool_parse_failure_mode())
        from omni_flow.control_flow import native
        from omni_flow.utils.native_runtime.hook_adapters import is_default_hook
        from inspect import getattr_static
        from .native_route import PreparedChatHttpRoute

        for name, callback in _NATIVE_HTTP_DEFAULT_HOOKS.items():
            declared = getattr_static(self, name)
            if isinstance(declared, PreparedChatHttpRoute):
                # Inspect the declaration without recursively binding this route.
                # Only the explicitly selected converter owns this native route.
                if protocol == "prepared_chat" and declared.prepare is prepare:
                    continue
                raise TypeError(f"Entry inference {protocol} cannot bypass custom {name}; bind an explicit native HTTP implementation")
            if not is_default_hook(getattr(self, name), callback):
                raise TypeError(f"Entry inference {protocol} cannot bypass custom {name}; bind an explicit native HTTP implementation")
        def require_transform(name, value):
            if not isinstance(value, native().RustImplementation) or value.kind != "transform":
                raise TypeError(f"Entry inference {protocol} {name} requires an explicit Rust transform")
            value.require_native_framework()
            return value

        if prepare is not None:
            prepare = require_transform("prepare", prepare)
        native_materialize = materialize is None and is_default_hook(
            self._materialize_graph_http_fields, _DEFAULT_GRAPH_HTTP_MATERIALIZE)
        if not native_materialize:
            materialize = require_transform("materialize", materialize if materialize is not None
                                            else self._materialize_graph_http_fields)
        default_media = is_default_hook(self._openai_media_part, _DEFAULT_GRAPH_HTTP_MEDIA)
        media = None if default_media else require_transform("media", self._openai_media_part)
        if media is not None and self.GRAPH_HTTP_MEDIA_TYPES is not None:
            raise TypeError("Entry inference cannot combine custom media transform with native file types")
        media_policy = None
        if default_media and self.GRAPH_HTTP_MEDIA_TYPES is None:
            from .media import default_media_policy
            media_policy = default_media_policy()
        plans = {name: self._native_origin_plan(name) for name in self._name_to_gid}
        policies = {}
        for name in plans:
            policy = self.graph_http_terminal_policy(name)
            if policy is not None:
                policies[name] = dict(retain_keys=list(policy.retain_keys),
                                      required_keys=list(policy.required_keys))
        output_service = None
        if native_materialize:
            factory = getattr(self.memory_manager, "native_output_service", None)
            if factory is not None:
                output_service = factory()
        from .output_codec import graph_chat_options, output_protocols, http_output_codecs
        if not hasattr(self, "_graph_http_request_limits"):
            merged_limits = dict(self.GRAPH_HTTP_REQUEST_LIMITS)
            configured_limits = (self.config or {}).get("graph_http_request_limits")
            if configured_limits is not None:
                if not isinstance(configured_limits, dict):
                    raise TypeError("entry.graph_http_request_limits must be a mapping")
                for graph_name, limit_value in configured_limits.items():
                    parsed_limit = int(limit_value)
                    if parsed_limit < 1:
                        raise ValueError(f"entry.graph_http_request_limits[{graph_name!r}] must be >= 1")
                    merged_limits[str(graph_name)] = parsed_limit
            self._graph_http_request_limits = {
                name: native().RequestCountLimiter(limit, count_sessions=False)
                for name, limit in merged_limits.items()
            }
        return native().NativeGraphHttpRoute(
            plans,
            dict(role=self.name, protocol=protocol, cancel_pre_call=getattr(self, "DEFAULT_CANCEL_PRE_CALL", True),
                 models=self.webui_config.get("models", []),
                 input_fields=list(_OPENAI_GRAPH_INPUT_FIELDS),
                 text_output=self.GRAPH_HTTP_TEXT_OUTPUT_KEY, policies=policies,
                 cancel_reasons=sorted(self.GRAPH_HTTP_CANCEL_REASONS),
                 interrupt_name=self.GRAPH_HTTP_INTERRUPT_NAME,
                 chat_options=dict(chat_options or {}), output_codecs=http_output_codecs(self),
                 graph_chat_options=graph_chat_options(self),
                 non_tool_graphs=[name for name, spec in output_protocols(self).items() if not spec.get("tools", False)],
                 media_file_types=self.GRAPH_HTTP_MEDIA_TYPES, default_media_policy=media_policy,
                 native_only=True, materialize_plain=materialize is not None,
                native_materialize=native_materialize,
                reload_chunk_tokens=int(self.config.get("reload_chunk_tokens", -1)),
                reload_max_chunks=int(self.config.get("reload_max_chunks", 0))),
            materialize, media, None, prepare, native_output=output_service, playback=self._playback_registry(), request_limits=self._graph_http_request_limits,
        )

    def _native_origin_plan(self, name):
        plan = super()._native_origin_plan(name)
        from .output_codec import bind_graph_result
        bind_graph_result(self, name, plan)
        return plan

    async def chat_output_options(self, graph_name, payload, overrides=None):
        raise TypeError("Entry inference chat_output_options requires an explicit native HTTP implementation; Python request orchestration was removed")

    def prepared_chat_http(self, prepare, *, materialize=None, chat_options=None):
        """Bind explicit native conversion to the Rust graph/HTTP owner.

        Python business overrides must provide a native HTTP implementation;
        they are rejected at startup rather than silently skipped or replayed.
        """
        return self._native_graph_http_route("prepared_chat", None,
            prepare=prepare, materialize=materialize, chat_options=chat_options)

    @staticmethod
    def _require_native_inference_handler(method, path, handler):
        return HttpServer._require_native_inference_handler(method, path, handler)

    def _playback_registry(self):
        """Native business positions; never an MM/history lifecycle authority."""
        if self.GRAPH_HTTP_PLAYBACK is None:
            return None
        registry = getattr(self, "_entry_playback", None)
        if registry is None:
            from omni_flow.control_flow import native
            registry = self._entry_playback = native().EntryPlayback(dict(self.GRAPH_HTTP_PLAYBACK))
        return registry

    def _prepare_entry_graph_inputs(self, name, session_id, input_params):
        registry = self._playback_registry()
        return (input_params if registry is None else
                registry.prepare(name, session_id, dict(input_params)))

    async def start_graph_call(self, name, session_id, input_params, **kwargs):
        return await super().start_graph_call(
            name, session_id, self._prepare_entry_graph_inputs(name, session_id, input_params), **kwargs)

    async def graph_call_with_cancel(self, name, session_id, input_params, on_result, *args, **kwargs):
        return await super().graph_call_with_cancel(
            name, session_id, self._prepare_entry_graph_inputs(name, session_id, input_params),
            on_result, *args, **kwargs)

    async def _materialize_graph_http_fields(self, fields):
        raise TypeError("Entry inference _materialize_graph_http_fields requires an explicit native HTTP implementation; Python request orchestration was removed")

    def stop(self) -> None:
        try:
            self._stop_version_readiness_watcher()
            if self.outer_http_server is not None and hasattr(
                self.outer_http_server, "stop"
            ):
                self.outer_http_server.stop()
        finally:
            super().stop()

    async def stop_async(self):
        self._stop_version_readiness_watcher()
        server = self.outer_http_server
        try:
            if server is not None:
                close = getattr(server, "aclose", None)
                if close is not None:
                    await close()
                elif hasattr(server, "stop"):
                    server.stop()
        finally:
            await super().stop_async()

    def mount_webui_http(self, http_server: Any, *, mount_models: bool = True) -> None:
        http_server.register_administrative_route(
            "GET",
            "/webui/config",
            self._handle_webui_config_request,
        )
        if mount_models:
            http_server.register_administrative_route(
                "GET",
                "/v1/models",
                self._handle_models_request,
            )

    def _webui_config_path(self) -> Path:
        configured = self.WEBUI_CONFIG_PATH or os.environ.get(
            "OMNI_FLOW_WEBUI_CONFIG", ""
        )
        if configured:
            return Path(configured).expanduser().resolve()
        return (
            Path(inspect.getfile(type(self))).resolve().parent / "webui" / "model.yaml"
        )

    def _load_webui_config(self) -> Dict[str, Any]:
        path = self._webui_config_path()
        if not path.is_file():
            logger.info("[EntryImpl] no WebUI config at %s", path)
            return {}
        try:
            payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise RuntimeError(f"failed to load WebUI config {path}: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError(f"WebUI config root must be a mapping: {path}")
        models = payload.get("models")
        if not isinstance(models, list) or not models:
            raise ValueError(
                f"WebUI config must define a non-empty models list: {path}"
            )
        self._validate_webui_models(models, path)
        logger.info("[EntryImpl] loaded WebUI config from %s", path)
        return payload

    @staticmethod
    def _validate_webui_models(models: List[Any], path: Path) -> None:
        for index, model in enumerate(models):
            if not isinstance(model, dict):
                raise ValueError(f"models[{index}] must be a mapping: {path}")
            if not isinstance(model.get("id"), str) or not model["id"].strip():
                raise ValueError(f"models[{index}].id must be a non-empty string: {path}")
            capabilities = model.get("capabilities")
            if not isinstance(capabilities, dict):
                raise ValueError(f"models[{index}].capabilities is required: {path}")
            for field in ("input_modalities", "output_modalities"):
                values = capabilities.get(field)
                if not isinstance(values, list) or not values:
                    raise ValueError(
                        f"models[{index}].capabilities.{field} must be a non-empty list: {path}"
                    )
            realtime = model.get("realtime")
            if not isinstance(realtime, dict) or not isinstance(
                realtime.get("enabled"), bool
            ):
                raise ValueError(
                    f"models[{index}].realtime.enabled must be boolean: {path}"
                )
            private_fields = sorted(
                _WEBUI_FORBIDDEN_REALTIME_FIELDS.intersection(realtime)
            )
            if private_fields:
                raise ValueError(
                    f"models[{index}].realtime contains Entry-only fields "
                    f"{private_fields}: {path}"
                )
            for field in ("vad", "video"):
                node = realtime.get(field)
                if not isinstance(node, dict) or not isinstance(
                    node.get("enabled"), bool
                ):
                    raise ValueError(
                        f"models[{index}].realtime.{field}.enabled must be boolean: {path}"
                    )
            vad = realtime["vad"]
            video = realtime["video"]
            private_video_fields = sorted(
                _WEBUI_FORBIDDEN_VIDEO_POLICY_FIELDS.intersection(video)
            )
            if private_video_fields:
                raise ValueError(
                    f"models[{index}].realtime.video contains Entry-only fields "
                    f"{private_video_fields}: {path}"
                )
            vad_location = str(vad.get("location") or "browser").strip().lower()
            if vad_location == "server":
                private_vad_fields = sorted(
                    _WEBUI_FORBIDDEN_SERVER_VAD_FIELDS.intersection(vad)
                )
                if private_vad_fields:
                    raise ValueError(
                        f"models[{index}].realtime.vad contains Entry-only fields "
                        f"{private_vad_fields}: {path}"
                    )
            if (
                realtime["enabled"]
                and vad["enabled"]
                and vad_location == "browser"
                and not str(vad.get("provider") or vad.get("strategy") or "").strip()
            ):
                raise ValueError(
                    f"models[{index}].realtime.vad.provider or strategy is required: {path}"
                )
            if realtime["enabled"]:
                transport = realtime.get("transport")
                mode = (
                    str(transport.get("mode") or "").strip()
                    if isinstance(transport, dict)
                    else str(transport or "").strip()
                )
                if not mode:
                    # Browser-segmented VAD is the backwards-compatible
                    # implicit transport used by existing ASR examples.
                    mode = "segmented_http" if vad.get("enabled") else ""
                supported = {
                    "segmented_http",
                    "websocket_turns",
                    "full_duplex",
                    # Legacy spelling retained for PersonaPlex configs.
                    "websocket_pcm_f32le",
                }
                if mode not in supported:
                    raise ValueError(
                        f"models[{index}].realtime.transport mode {mode!r} is unsupported: {path}"
                    )
                location = vad_location
                if location not in {"browser", "server", "none"}:
                    raise ValueError(
                        f"models[{index}].realtime.vad.location must be browser, server, or none: {path}"
                    )
                if location == "none" and vad["enabled"]:
                    raise ValueError(
                        f"models[{index}].realtime.vad cannot be enabled when location is none: {path}"
                    )
                if mode == "segmented_http" and (
                    not vad["enabled"] or location != "browser"
                ):
                    raise ValueError(
                        f"models[{index}].realtime segmented_http requires enabled browser VAD: {path}"
                    )
                if mode == "websocket_turns" and (
                    not vad["enabled"] or location != "server"
                ):
                    raise ValueError(
                        f"models[{index}].realtime websocket_turns requires enabled server VAD: {path}"
                    )
                if mode in {"websocket_turns", "full_duplex", "websocket_pcm_f32le"}:
                    endpoint = (
                        transport.get("endpoint")
                        if isinstance(transport, dict)
                        else realtime.get("endpoint")
                    )
                    if not str(endpoint or "").strip():
                        raise ValueError(
                            f"models[{index}].realtime transport endpoint is required for {mode}: {path}"
                        )

    async def _handle_webui_config_request(self, _web_req):
        if not self.webui_config:
            return web.json_response(
                {"error": "WebUI config is not available"}, status=404
            )
        payload = dict(self.webui_config)
        payload["_entry"] = {"api": self.WEBUI_API}
        return web.json_response(payload)

    async def _handle_models_request(self, _web_req):
        rows = []
        configured_models = getattr(self, "webui_config", {}).get("models", [])
        if not configured_models:
            configured_models = [
                {"id": model_id} for model_id in getattr(self, "MODEL_IDS", ())
            ]
        for model in configured_models:
            if isinstance(model, dict) and str(model.get("id") or "").strip():
                rows.append(
                    {"id": str(model["id"]), "object": "model", "owned_by": "omni-flow"}
                )
        if not rows:
            return web.json_response(
                {"error": {
                    "message": "No models declared; configure WebUI models or MODEL_IDS.",
                    "type": "service_unavailable",
                    "code": "model_catalog_unavailable",
                }},
                status=503,
            )
        return web.json_response({"object": "list", "data": rows})

    def _openai_model_config(self, model_id: str) -> Dict[str, Any]:
        for model in self.webui_config.get("models", []):
            if not isinstance(model, dict):
                continue
            aliases = model.get("aliases") or []
            if model.get("id") == model_id or model_id in aliases:
                return model
        return {}

    def _apply_openai_request_defaults(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        from omni_flow.control_flow import native
        model = dict(self._openai_model_config(str(payload.get("model") or "")))
        model["id"] = payload.get("model") or ""
        return native().http_request_defaults(payload, [model])

    @staticmethod
    def _openai_session_id(payload: Mapping[str, Any]) -> str:
        from omni_flow.control_flow import native
        return native().http_session_id(dict(payload))

    def _build_openai_graph_request(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        from omni_flow.control_flow import native
        model = dict(self._openai_model_config(str(payload.get("model") or "")))
        model["id"] = payload.get("model") or ""
        request = native().http_graph_request(payload, [model], list(_OPENAI_GRAPH_INPUT_FIELDS))
        request["meta"]["session_id"] = self._openai_session_id(payload)
        return request

    @staticmethod
    def _openai_media_part(value: str) -> Optional[Dict[str, Any]]:
        raise TypeError("Entry media requires an explicit native media policy or transform; Python request media conversion was removed")

    async def _handle_openai_chat(self, web_req: web.Request):
        raise TypeError("Entry inference _handle_openai_chat requires an explicit native HTTP implementation; Python request orchestration was removed")

    async def _handle_openai_transcription(self, web_req: web.Request):
        raise TypeError("Entry inference _handle_openai_transcription requires an explicit native HTTP implementation; Python request orchestration was removed")

    # ────────── 子类需实现 ────────────────────────────────────────────

    @staticmethod
    def graph_result_payload(
        result: GraphCallResult,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Validate the framework result envelope before resolving values."""
        if not result.success:
            raise RuntimeError(result.error or "graph call failed")
        wait_outputs = result.wait_outputs_or or {}
        finish_flags = result.finish_flags_or or {}
        if not isinstance(wait_outputs, dict):
            raise TypeError(
                "GraphCallResult.wait_outputs_or must be a dict, got "
                f"{type(wait_outputs).__name__}"
            )
        if not isinstance(finish_flags, dict):
            raise TypeError(
                "GraphCallResult.finish_flags_or must be a dict, got "
                f"{type(finish_flags).__name__}"
            )
        return wait_outputs, finish_flags

    async def resolved_graph_result_payload(
        self,
        result: GraphCallResult,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        raise TypeError("Entry inference resolved_graph_result_payload requires an explicit native HTTP implementation; Python request orchestration was removed")

    @staticmethod
    def audio_pcm16_bytes(parts: Any) -> bytes:
        """Convert one or more normalized PCM tensors/arrays to s16le bytes."""
        chunks = parts if isinstance(parts, (list, tuple)) else [parts]
        output = []
        for chunk in chunks:
            if hasattr(chunk, "detach"):
                chunk = chunk.detach().float().cpu().numpy()
            samples = np.asarray(chunk, dtype=np.float32).reshape(-1)
            output.append(
                (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
            )
        return b"".join(output)

    @staticmethod
    def audio_wav_bytes(pcm: bytes, sample_rate: int) -> bytes:
        """Wrap mono s16le PCM in a WAV container."""
        from omni_flow.control_flow import native
        return native().audio_wav_bytes(pcm, int(sample_rate))

    async def graph_audio_response(
        self,
        web_request: web.Request,
        *,
        graph_name: str,
        session_id: str,
        graph_calls: Sequence[Tuple[Mapping[str, Any], Mapping[str, Any]]],
        default_sample_rate: int,
        stream: bool,
        stream_format: str = "audio",
        audio_output_key: str = "audio_parts",
        sample_rate_key: str = "sample_rate",
        sequence_key: str = "decoded_sequence_no",
        finished_key: str = "decoder_finish",
        json_record_extra: Optional[Callable[[int, int], Mapping[str, Any]]] = None,
    ) -> web.StreamResponse:
        raise TypeError("Entry inference graph_audio_response requires an explicit native HTTP implementation; Python request orchestration was removed")

    @staticmethod
    def _parse_graph_http_body(raw_body: bytes) -> Dict[str, Any]:
        request_data = json.loads(raw_body)
        if not isinstance(request_data, dict):
            raise ValueError("request body must be a JSON object")
        return request_data

    def graph_http_output_text(self, wait_outputs: Mapping[str, Any]) -> str:
        """Hook: return the text delta carried by one wait frame."""
        value = wait_outputs.get(self.GRAPH_HTTP_TEXT_OUTPUT_KEY)
        if value is None:
            return ""
        if isinstance(value, (list, tuple)):
            return "".join(str(item) for item in value)
        return str(value)

    @staticmethod
    def graph_http_output_token_count(wait_payload: Any) -> int:
        """Count generated token ids in one serialized WAIT payload.

        Decode may batch several generated ids into one callback.  Counting
        callbacks therefore under-reports output tokens and corrupts TPOT.
        """

        return output_token_delta_count(wait_payload)

    def graph_http_wait_payload(self, wait_outputs: Mapping[str, Any]) -> Any:
        """Hook: build the serializable payload for one graph wait frame."""

        config = self.GRAPH_HTTP_PCM_OUTPUT
        values = dict(wait_outputs)
        if config is not None and values.get(config["input"]) is not None:
            from omni_flow.control_flow import native
            pcm = self.audio_pcm16_bytes(values.pop(config["input"]))
            rate = int(values.get(config["sample_rate_field"], config["default_sample_rate"]))
            values[config["output"]] = native().http_pcm_audio(pcm, rate)
        return self.all_to_list(values)

    def graph_http_finish_payload(
        self,
        finish_flags: Mapping[str, Any],
        accumulated_output_text: str,
    ) -> Any:
        """Hook: build the serializable finish-frame payload."""
        payload = self.all_to_list(dict(finish_flags))
        if isinstance(payload, dict):
            payload["full_output_text"] = accumulated_output_text
        return payload

    def graph_http_terminal_policy(
        self, graph_name: str
    ) -> Optional[GraphHttpTerminalPolicy]:
        """Return the optional WAIT-to-terminal promotion policy for a graph."""

        policy = self.GRAPH_HTTP_TERMINAL_POLICIES.get(graph_name)
        if policy is not None and not isinstance(policy, GraphHttpTerminalPolicy):
            raise TypeError(
                "GRAPH_HTTP_TERMINAL_POLICIES values must be "
                "GraphHttpTerminalPolicy instances"
            )
        return policy

    @classmethod
    def is_graph_http_cancel_result(cls, result: GraphCallResult) -> bool:
        """Return whether a failed graph envelope is an expected user cancel."""
        return (
            not result.success
            and str(result.error or "") in cls.GRAPH_HTTP_CANCEL_REASONS
        )

    def graph_http_cancel_session_ids(self, session_id: str) -> Tuple[str, ...]:
        """Map one client session to the graph sessions that it owns."""
        return (session_id,)

    async def graph_http_control_response(
        self, name: str, session_id: Optional[str]
    ) -> Optional[web.Response]:
        raise TypeError("Entry inference graph_http_control_response requires an explicit native HTTP implementation; Python request orchestration was removed")

    @staticmethod
    async def _write_graph_http_chunk(
        stream_resp: web.StreamResponse,
        chunk: Mapping[str, Any],
    ) -> bool:
        raise TypeError("Entry inference _write_graph_http_chunk requires an explicit native HTTP implementation; Python request orchestration was removed")

    async def _handle_http_request(
        self,
        web_req,
        *,
        request_data: Optional[Mapping[str, Any]] = None,
        stream_response: Optional[web.StreamResponse] = None,
    ):
        raise TypeError("Entry inference _handle_http_request requires an explicit native HTTP implementation; Python request orchestration was removed")

    def tool_parse_failure_mode(self) -> str:
        """Resolve the validated Entry-level tool parse failure policy."""
        mode = (getattr(self, "config", None) or {}).get(
            "tool_parse_failure_mode", self.TOOL_PARSE_FAILURE_MODE
        )
        if mode not in ("error", "fallback_text"):
            raise ValueError(
                f"tool_parse_failure_mode must be 'error' or 'fallback_text', got {mode!r}"
            )
        return mode

    @staticmethod
    def resolve_entry_bind(
        default_host: str = "127.0.0.1",
        default_port: int = 8181,
        *,
        host_env: Optional[str] = None,
        port_env: Optional[str] = None,
    ) -> Tuple[str, int]:
        """Resolve entry http bind host/port with env overrides.

        - ``OMNI_FLOW_ENTRY_HOST`` overrides ``default_host`` when non-empty.
        - ``OMNI_FLOW_ENTRY_PORT`` overrides ``default_port`` when it is a valid int in (1, 65535).
        - Optional subclass ``host_env`` / ``port_env`` act as fallback defaults before ``default_host`` / ``default_port``.
        """
        fallback_host = (os.environ.get(host_env) or "").strip() if host_env else ""
        host = (os.environ.get("OMNI_FLOW_ENTRY_HOST") or "").strip() or fallback_host or default_host
        port = default_port
        for env_name in (*( (port_env,) if port_env else () ), "OMNI_FLOW_ENTRY_PORT"):
            raw_port = (os.environ.get(env_name) or "").strip()
            if not raw_port:
                continue
            try:
                parsed = int(raw_port)
            except ValueError:
                logger.warning(
                    "[EntryImpl] ignore invalid %s=%s (not integer)",
                    env_name,
                    raw_port,
                )
                continue
            if 1 <= parsed <= 65535:
                port = parsed
            else:
                logger.warning(
                    "[EntryImpl] ignore invalid %s=%s (out of range)",
                    env_name,
                    raw_port,
                )
        return host, port

    # ────────── timeline 采集侧 / 对外公开（从 RoleImpl 搬入）──────────

    async def collect_timeline(
        self,
        *,
        session: Optional[str] = None,
        output_path: Optional[str] = None,
    ) -> "Any":
        """broadcast 拉全角色快照 → GlobalReport（§7.2）。output_path 非空则导出。

        entry 专属：向服务发现里的全部角色 zmq handler 广播 dump 请求并汇总。
        （worker 侧的 ``_handle_timeline_dump`` 提供各自快照，仍在 RoleImpl。）
        """
        return await collector.collect(
            self.http_server,
            self.server_register,
            session=session,
            output_path=output_path,
        )

    async def profile_cluster(
        self,
        run_workload: "Any" = None,
        *,
        session: Optional[str] = None,
        output_path: Optional[str] = None,
    ) -> "Any":
        """zmq 广播 start → 跑 run_workload → 广播 stop 收结果（§7.5）。entry 专属。"""
        return await collector.profile_cluster(
            self.http_server,
            self.server_register,
            run_workload,
            session=session,
            output_path=output_path,
        )

    def mount_observability_http(self, http_server: Any) -> None:
        """Mount all observability APIs once for this HTTP server."""
        if getattr(http_server, '_omni_observability_mounted', False):
            return
        self.mount_timeline_http(http_server)
        self.mount_profiler_http(http_server)
        self.mount_resources_http(http_server)
        http_server._omni_observability_mounted = True

    def mount_resources_http(self, http_server: Any) -> None:
        """Mount native resource topology & dynamic role conversion routes on any Entry."""
        server_register = getattr(self, "server_register", None)
        registry = getattr(server_register, "_native", server_register)
        if registry is None:
            return
        from omni_flow.control_flow import native
        graphs = {}
        graph_names = (
            getattr(self, "_name_to_gid", None)
            or getattr(self, "_graph_call_names", None)
            or getattr(self, "graph_call_map", {})
        )
        for name in graph_names:
            try:
                gid = (getattr(self, "_name_to_gid", None) or {}).get(name)
                compiled = (getattr(self, "plans", None) or {}).get(gid) if gid is not None else None
                if compiled is not None:
                    graphs[name] = getattr(compiled, "_native", compiled)
                else:
                    graphs[name] = self._native_origin_plan(name)
            except Exception:
                continue
        routes = _AdministrativeHttpRoutes(http_server)
        routes.register_route(
            "GET",
            "/resources/snapshot",
            native().RustImplementation("core.resources.snapshot", None, graphs or None, None, registry),
        )
        routes.register_route(
            "POST",
            "/resources/convert",
            native().RustImplementation("core.resources.convert", None, None, None, registry),
        )
        routes.register_route(
            "GET",
            "/resources/operations",
            native().RustImplementation("core.resources.operations", None, None, None, registry),
        )
        routes.register_route(
            "POST",
            "/resources/operations",
            native().RustImplementation("core.resources.operations", None, None, None, registry),
        )
        routes.register_route(
            "GET",
            "/resources/scheduling",
            native().RustImplementation("core.resources.scheduling", None, None, None, registry),
        )
        routes.register_route(
            "POST",
            "/resources/scheduling",
            native().RustImplementation("core.resources.scheduling", None, None, None, registry),
        )
        routes.register_route(
            "GET",
            "/resources/cluster_policy",
            native().RustImplementation("core.resources.cluster_policy", None, None, None, registry),
        )
        routes.register_route(
            "POST",
            "/resources/cluster_policy",
            native().RustImplementation("core.resources.cluster_policy", None, None, None, registry),
        )
        routes.register_route(
            "GET",
            "/resources/versions",
            native().RustImplementation("core.versions.status", None, None, None, registry),
        )
        routes.register_route(
            "POST",
            "/resources/versions/transition",
            native().RustImplementation("core.versions.transition", None, None, None, registry),
        )

    def mount_profiler_http(self, http_server: Any) -> None:
        collector.mount_profiler_http(self, _AdministrativeHttpRoutes(http_server))

    def mount_timeline_http(
        self, http_server: Any, *, prefix: str = "/timeline"
    ) -> None:
        """一行接入对外 timeline HTTP（§7.5.4）：在给定原生 HttpServer 上挂
        GET {prefix}（拿快照）+ POST {prefix}/profile（跑一段 profile 收结果）。"""
        collector.mount_http(self, _AdministrativeHttpRoutes(http_server), prefix=prefix)

    async def collect_request_timeline_summaries(self) -> Dict[str, Any]:
        """Return summaries for request traces retained by each role."""
        return await collector.collect_request_trace_summaries(
            self.http_server,
            self.server_register,
        )

    async def collect_request_timelines(self) -> Dict[str, Any]:
        """Return timeline reports grouped by request trace."""
        return await collector.collect_request_traces(
            self.http_server,
            self.server_register,
        )

    async def collect_request_timeline(self, trace_id: str) -> Dict[str, Any]:
        """Return raw timeline spans for one request trace."""
        return await collector.collect_request_trace(
            self.http_server,
            self.server_register,
            trace_id=trace_id,
        )

    # ────────── token 拆包（批合并帧 → 逐 token）──────────────────────

    @staticmethod
    def _split_text_by_chars(text: str, n: int) -> List[str]:
        """把整批增分文本按**字符**平均切分成 n 段（分给 n 个 token）。

        中文安全：Python ``str`` 的索引/切片以 Unicode 码点为单位，一个汉字是
        一个码点，``text[a:b]`` 不会切断多字节字符（不同于按 bytes 切）。故直接
        按字符数平均分即可。

        平均策略：长度 L 分 n 段，前 ``L % n`` 段各 ``L//n + 1`` 字符，其余段
        ``L//n`` 字符（余数摊到前面，段数恒等于 n）。L < n 时前 L 段各 1 字符、
        其余段为空。n<=0 或空串时返回 n 个空串。
        """
        if n <= 0:
            return []
        L = len(text)
        if L == 0:
            return [""] * n
        base, rem = divmod(L, n)
        segs: List[str] = []
        pos = 0
        for i in range(n):
            take = base + (1 if i < rem else 0)
            segs.append(text[pos : pos + take])
            pos += take
        return segs

    @staticmethod
    def _split_merged_tokens(wait_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """把 sglang 批合并帧拆回逐 token 的 dict 列表。

        合并帧约定（sglang_backend decode 批合并）：
          - ``output_tokens``: List[int]，本 forward 的全部 token id（顺序即生成序）。
          - ``step``: List[int]，与 output_tokens 等长的逐 token step。
          - ``output_text``: 单 str，整批增分文本。拆包时按**字符平均切分**到各
            token（中文安全，见 ``_split_text_by_chars``）。
          - 其余字段（max_new_tokens/prefix_len/extend_len/finish/full_output_tokens/
            full_output_text 等）是**整批一次性**语义，只挂到**最后一个** token
            （批末帧），其余 token 不带——对齐合并前"末帧才带 finish/full_*"。

        返回逐 token dict 列表；每个 dict 形如
        ``{"output_text": str, "output_tokens": [单int], "step": 单int, ...}``，
        与合并前业务 on_result 收到的单 token 帧结构一致。

        兼容：若 output_tokens 不是 list（未合并 / 老格式），原样包成单元素返回。
        """
        toks = wait_data.get("output_tokens")
        steps = wait_data.get("step")
        # 非合并帧（output_tokens 非 list 或缺失）：原样返回单帧，保证向后兼容。
        if not isinstance(toks, list):
            return [dict(wait_data)]

        n = len(toks)
        if n == 0:
            return []

        # 整批一致 / 末帧字段：除 output_text/output_tokens/step 外的所有 key。
        _per_token_keys = {"output_text", "output_tokens", "step"}
        batch_tail_fields = {
            k: v for k, v in wait_data.items() if k not in _per_token_keys
        }
        _text = wait_data.get("output_text", "")
        _text_segs = EntryImpl._split_text_by_chars(
            _text if isinstance(_text, str) else str(_text), n
        )
        # step 缺失或长度不匹配时用索引兜底（保证逐 token 有 step）。
        if not isinstance(steps, list) or len(steps) != n:
            steps = list(range(n))

        out: List[Dict[str, Any]] = []
        for i in range(n):
            frame: Dict[str, Any] = {
                "output_text": _text_segs[i],
                "output_tokens": [toks[i]],
                "step": steps[i],
            }
            if i == n - 1:
                # 末 token 承接整批一致 / finish / full_* 字段。
                frame.update(batch_tail_fields)
            out.append(frame)
        return out

    def wrap_on_result_split(
        self,
        callback: Callable[[GraphCallResult], "Any"],
    ) -> Callable[[GraphCallResult], "Any"]:
        raise TypeError("Entry inference callbacks require an explicit native result binding; Python MM/result loops were removed")

    def resolve_model_root(self) -> str:
        """Resolve model directory from Entry config, any peer role config, or env."""
        candidates: List[str] = []
        cfg = self.config if isinstance(self.config, Mapping) else {}
        if cfg.get("model_path"):
            candidates.append(str(cfg["model_path"]))
        gcfg = self.global_config if isinstance(self.global_config, Mapping) else {}
        for role_cfg in gcfg.values():
            if not isinstance(role_cfg, Mapping):
                continue
            bp = role_cfg.get("backend_params")
            if isinstance(bp, Mapping) and bp.get("model_path"):
                candidates.append(str(bp["model_path"]))
            if role_cfg.get("model_path"):
                candidates.append(str(role_cfg["model_path"]))
        env_root = os.environ.get("OMNI_FLOW_MODEL_ROOT")
        if env_root:
            candidates.append(str(env_root))
        for raw in candidates:
            expanded = os.path.expandvars(raw).strip()
            if expanded and "${" not in expanded:
                return expanded
        return ""

    def resolve_cache_route_config(
        self,
        graph_cfg: Optional[Mapping[str, Any]] = None,
        *,
        live: bool = False,
    ) -> Tuple[Dict[str, Any], Any, Optional[Mapping[str, Any]]]:
        """Merge live/resource/entry/graph `cache_route` settings into `(node_cfg, policy, backend_cfg)`.

        Subclasses may override this hook to customize defaults (e.g. short/long thresholds,
        page alignment, `route_policy_implementation`, or `media_layout`) while staying on the
        100% native Rust zero-GIL `entry.cache_route` path.
        """
        from omni_flow.compute_flow.entry.cache_route import CacheRoutePolicy

        node_cfg: Dict[str, Any] = {}
        live_sched = None
        if live and self.server_register is not None and hasattr(self.server_register, "scheduling_config"):
            try:
                live_sched = self.server_register.scheduling_config()
            except Exception:
                live_sched = None
        res_sched = (
            live_sched
            if isinstance(live_sched, Mapping)
            else (((self.resource_config or {}).get("resources") or {}).get("scheduling") or {})
        )
        if isinstance(res_sched.get("cache_affinity"), Mapping):
            node_cfg.update(res_sched["cache_affinity"])
        if isinstance(res_sched.get("branch_routing"), Mapping):
            node_cfg.update(res_sched["branch_routing"])
        if isinstance((self.config or {}).get("cache_route"), Mapping):
            node_cfg.update(self.config["cache_route"])
        if isinstance(graph_cfg, Mapping):
            if live:
                for key, val in graph_cfg.items():
                    if key not in node_cfg or key in (
                        "short_prefill_role",
                        "long_prefill_role",
                        "decode_role",
                        "global_parameter",
                        "parameter",
                        "page_tokens",
                        "modality_meta_mode",
                        "media_layout",
                        "route_policy_implementation",
                    ):
                        node_cfg[key] = val
            else:
                node_cfg.update(graph_cfg)
        prefill_role_name = str(node_cfg.get("short_prefill_role", "llm_prefill"))
        backend_cfg = (
            ((self.global_config or {}).get(prefill_role_name) or {}).get("backend_params")
            or ((self.global_config or {}).get("llm") or {}).get("backend_params")
            or self.config
        )
        if "page_tokens" not in node_cfg and isinstance(backend_cfg, Mapping):
            ps = backend_cfg.get("page_size") or backend_cfg.get("kv_page_size")
            if ps:
                node_cfg["page_tokens"] = int(ps)
        policy = CacheRoutePolicy.from_config(node_cfg)
        return node_cfg, policy, backend_cfg

    def resolve_media_layout_spec(self, modality: str = "image") -> Optional[Dict[str, Any]]:
        """Return declarative Rust `MediaLayoutSpec` dict for zero-hop `local_rust`
        modality metadata computation. Subclasses/examples may override this to
        derive geometry parameters from `config.json` / `preprocessor_config.json`.
        """
        cfg = self.config or {}
        cache_cfg = cfg.get("cache_route") if isinstance(cfg.get("cache_route"), Mapping) else {}
        raw = cache_cfg.get("media_layout") or cfg.get("media_layout")
        if isinstance(raw, Mapping):
            if "family" in raw:
                return dict(raw)
            per_mod = raw.get(modality)
            if isinstance(per_mod, Mapping):
                return dict(per_mod)
        return None

    async def estimate_modality_meta(
        self, meta, item: Mapping[str, Any]
    ) -> Optional[Tuple[int, int]]:
        """Overridable per-example hook to compute `(modality_hash_id, modality_token_len)`
        locally (e.g. custom sampling, video frame selection, or dynamic sizing) without
        calling `vision_encoder.inspect_meta`.

        When left unoverridden, `entry.cache_route` stays on the 100% native Rust path
        (supporting both `encoder_inspect` and `local_rust` header+geometry fast path).
        """
        return None

    def decide_cache_route_branch(
        self,
        meta,
        *,
        total_tokens: int,
        affinity_by_role: Mapping[str, Sequence[Mapping[str, Any]]],
        policy: Any,
        params: Mapping[str, Any],
        primary_available: bool = True,
        long_prefill_available: bool = True,
    ) -> Tuple[str, Dict[str, Any]]:
        """Overridable short/long Prefill branch scheduling hook.

        Subclasses can override ONLY this method (and reuse `build_cache_route_hints`
        or `super().decide_cache_route_branch(...)`) to customize request routing rules
        while inheriting all modality expansion, native async Data Flow affinity queries,
        replica availability probing, and deferred encode frame dispatch.
        """
        from omni_flow.compute_flow.entry.cache_route import decide_prefill_branch

        return decide_prefill_branch(
            total_tokens,
            affinity_by_role,
            policy,
            primary_available=primary_available,
            long_prefill_available=long_prefill_available,
        )

    def postprocess_cache_route_result(
        self,
        meta,
        result: Dict[str, Any],
        *,
        params: Mapping[str, Any],
        policy: Any,
    ) -> Dict[str, Any]:
        """Optional hook to inspect or annotate the final `entry.cache_route` payload."""
        return result

    async def cache_route(self, meta, input_params):
        """Generic Entry cache-aware routing interface (`entry.cache_route`).

        Combines `full_text_ids` with encoder-returned `(hash_id, len)` spans,
        queries Data Flow for per-role Top-K matched token counts via native
        async IO, and returns either `to_short_prefill` or `to_long_prefill`
        plus `cache_affinity_hints` to drive graph `inputs_or` routing.
        """
        from omni_flow.compute_flow.entry.cache_route import (
            CacheRoutePolicy,
            resolve_data_flow_namespace,
            resolve_data_flow_parameter_identity,
            route_cache_aware_async,
        )

        def _unwrap_alloc(value):
            if hasattr(value, "value") and hasattr(value, "source") and getattr(value, "source", None) is None:
                return value.value
            return value

        def _unwrap_scalar(value):
            while isinstance(value, (list, tuple)) and len(value) == 1:
                value = value[0]
            return _unwrap_alloc(value)

        def _unwrap_list(value):
            if value is None:
                return []
            if isinstance(value, (list, tuple)):
                out = []
                for item in value:
                    unwrapped = _unwrap_scalar(item)
                    if isinstance(unwrapped, (list, tuple)):
                        out.extend(_unwrap_scalar(sub) for sub in unwrapped)
                    elif unwrapped is not None:
                        out.append(unwrapped)
                return out
            unwrapped = _unwrap_alloc(value)
            if isinstance(unwrapped, (list, tuple)):
                return list(unwrapped)
            return [unwrapped] if unwrapped is not None else []

        def _flatten_forward_value(value):
            if isinstance(value, list) and len(value) == 1 and isinstance(value[0], list):
                return value[0]
            return value

        params = dict(input_params or {})
        raw_full_text_ids = params.get("full_text_ids")
        full_text_ids = _unwrap_scalar(raw_full_text_ids)
        if (
            full_text_ids is not None
            and hasattr(full_text_ids, "source")
            and getattr(full_text_ids, "source", None) is not None
            and self.memory_manager is not None
            and hasattr(self.memory_manager, "get_real_tensor_async")
        ):
            resolved = await self.memory_manager.get_real_tensor_async({"full_text_ids": full_text_ids})
            full_text_ids = resolved.get("full_text_ids")
        if full_text_ids is None:
            raise ValueError("entry.cache_route requires full_text_ids")
        pad_list = _unwrap_list(params.get("pad_token_id"))
        pad_token_id = pad_list[0] if pad_list else None
        raw_modality_count = _unwrap_scalar(params.get("modality_count"))
        modality_count = int(raw_modality_count or 0)
        modality_hash_id = params.get("modality_hash_id")
        if modality_hash_id is None:
            modality_hash_id = params.get("hash_id")
        modality_token_len = params.get("modality_token_len")

        graph_cfg = getattr(meta, "config_from_graph", None)
        node_cfg, policy, backend_cfg = self.resolve_cache_route_config(graph_cfg, live=True)
        raw_ids = full_text_ids.tolist() if hasattr(full_text_ids, "tolist") else list(full_text_ids)
        hashes: List[Any] = []
        lens: List[int] = []
        offsets: List[int] = []
        source_lengths: List[int] = []
        local_computed_hashes: Optional[List[int]] = None
        local_computed_lens: Optional[List[int]] = None
        modality_meta_mode = str(
            node_cfg.get("modality_meta_mode")
            or os.environ.get("OMNI_FLOW_CACHE_ROUTE_MEDIA_MODE")
            or "auto"
        ).strip().lower()
        if modality_count > 0:
            force_local = modality_meta_mode == "local_rust"
            allow_local = modality_meta_mode != "encoder_inspect"
            if not force_local and modality_hash_id is not None and modality_token_len is not None:
                hashes = _unwrap_list(modality_hash_id)
                lens = [int(v) for v in _unwrap_list(modality_token_len)]
            elif allow_local:
                raw_images = _unwrap_list(params.get("image"))
                raw_urls = _unwrap_list(params.get("image_url"))
                raw_explicit_hashes = _unwrap_list(params.get("hash_id") or params.get("modality_hash_id"))
                spec = node_cfg.get("media_layout")
                if not isinstance(spec, Mapping):
                    spec = self.resolve_media_layout_spec("image")
                computed_h: List[int] = []
                computed_l: List[int] = []
                for item_idx in range(modality_count):
                    item_ctx = {
                        "index": item_idx,
                        "image": raw_images[item_idx] if item_idx < len(raw_images) else None,
                        "image_url": raw_urls[item_idx] if item_idx < len(raw_urls) else None,
                        "hash_id": raw_explicit_hashes[item_idx] if item_idx < len(raw_explicit_hashes) else None,
                        "media_layout": spec,
                    }
                    estimated = await self.estimate_modality_meta(meta, item_ctx)
                    if estimated is None and isinstance(spec, Mapping):
                        from omni_flow.control_flow import native as _get_cf_native
                        _cf_native = _get_cf_native()
                        src = item_ctx["image"] if item_ctx["image"] is not None else item_ctx["image_url"]
                        src_str = src.get("url") if isinstance(src, Mapping) else src
                        spec_json = json.dumps(dict(spec))
                        raw_bytes = None
                        if isinstance(src_str, str) and src_str.startswith("data:"):
                            import base64
                            _, _, b64 = src_str.partition(",")
                            raw_bytes = base64.b64decode(b64)
                        elif isinstance(src_str, str) and src_str.startswith("omniflow-media://"):
                            from omni_flow.data_flow.client.media import read_media_bytes_async
                            raw_bytes = await read_media_bytes_async(src_str)
                        elif isinstance(src_str, str) and not src_str.startswith(("http://", "https://", "omniflow-media://")):
                            path_str = src_str[7:] if src_str.startswith("file://") else src_str
                            def _read_local_bytes(path_arg: str) -> bytes:
                                with open(path_arg, "rb") as fh:
                                    return fh.read()
                            raw_bytes = await asyncio.to_thread(_read_local_bytes, path_str)
                        tok_len = None
                        if raw_bytes is not None:
                            tok_len = _cf_native.compute_image_token_len_from_bytes(raw_bytes, spec_json)
                        elif spec.get("family") == "fixed_tokens":
                            tok_len = _cf_native.compute_modality_token_len(1, 1, spec_json)
                        if tok_len is not None:
                            url_val = str(item_ctx["image_url"]).strip() if item_ctx["image_url"] else ""
                            if url_val:
                                seed = (
                                    url_val
                                    if url_val.startswith(("url:", "hash:", "key:", "payload:"))
                                    else f"url:{url_val}"
                                )
                            else:
                                fallback_val = str(src_str or f"item-{item_idx}").strip()
                                seed = (
                                    fallback_val
                                    if fallback_val.startswith(("url:", "hash:", "key:", "payload:"))
                                    else f"payload:{fallback_val}"
                                )
                            explicit_h = item_ctx["hash_id"]
                            hid = (
                                int(explicit_h)
                                if isinstance(explicit_h, int) and not isinstance(explicit_h, bool)
                                else int(_cf_native.compute_modality_hash_id(seed, str(spec.get("processor_signature") or "")))
                            )
                            estimated = (hid, int(tok_len))
                    if estimated is None:
                        raise ValueError(
                            f"entry.cache_route could not resolve local modality meta for item {item_idx}; "
                            "configure media_layout, override estimate_modality_meta(), or use encoder_inspect mode"
                        )
                    computed_h.append(int(estimated[0]))
                    computed_l.append(int(estimated[1]))
                hashes = list(computed_h)
                lens = list(computed_l)
                local_computed_hashes = computed_h
                local_computed_lens = computed_l
            else:
                raise ValueError(
                    "entry.cache_route received modality_count > 0 without encoded modality inputs"
                )
            if len(hashes) != modality_count or len(lens) != modality_count:
                raise ValueError(
                    f"entry.cache_route modality_count ({modality_count}) does not match "
                    f"hashes ({len(hashes)}) / lens ({len(lens)})"
                )
            offsets = [int(v) for v in _unwrap_list(params.get("modality_offset"))]
            source_lengths = [int(v) for v in _unwrap_list(params.get("modality_source_length"))]
            if len(offsets) == len(hashes) == len(lens) and len(offsets) > 1:
                ordered = sorted(range(len(offsets)), key=lambda idx: offsets[idx])
                hashes = [hashes[idx] for idx in ordered]
                lens = [lens[idx] for idx in ordered]
                offsets = [offsets[idx] for idx in ordered]
                if len(source_lengths) == len(ordered):
                    source_lengths = [source_lengths[idx] for idx in ordered]
            if len(offsets) != len(hashes) or len(source_lengths) != len(hashes):
                offsets = []
                source_lengths = []

        namespace = resolve_data_flow_namespace(backend_cfg, self.resource_config)
        native_rev = os.environ.get("OMNI_FLOW_V2_NATIVE_REVISION") or ""
        if not native_rev and getattr(self.memory_manager, "revision", None):
            native_rev = str(self.memory_manager.revision)
        parameter, revision, schema, component = resolve_data_flow_parameter_identity(
            policy=policy,
            backend_config=backend_cfg,
            resource_config=self.resource_config,
            native_revision=native_rev,
        )
        resolved_policy = CacheRoutePolicy(
            short_prefill_role=policy.short_prefill_role,
            long_prefill_role=policy.long_prefill_role,
            decode_role=policy.decode_role,
            parameter=parameter,
            revision=revision,
            schema=schema,
            component=component,
            page_tokens=policy.page_tokens,
            macro_page_tokens=policy.macro_page_tokens,
            session_routing_enabled=policy.session_routing_enabled,
            top_k=policy.top_k,
            probe_timeout_ms=policy.probe_timeout_ms,
            short_max_uncached_tokens=policy.short_max_uncached_tokens,
            warm_hit_ratio_threshold=policy.warm_hit_ratio_threshold,
            branch_rules=policy.branch_rules,
            default_branch=policy.default_branch,
        )
        session_id = getattr(meta, "session_id", None) if meta is not None else None
        result = await route_cache_aware_async(
            registry=self.server_register,
            namespace=namespace,
            full_text_ids=raw_ids,
            policy=resolved_policy,
            pad_token_id=pad_token_id,
            modality_hash_ids=hashes,
            modality_token_lens=lens,
            modality_offsets=offsets,
            modality_source_lengths=source_lengths,
            session_id=session_id,
            branch_decider=lambda *, total_tokens, affinity_by_role, policy, primary_available=True, long_prefill_available=True: self.decide_cache_route_branch(
                meta,
                total_tokens=total_tokens,
                affinity_by_role=affinity_by_role,
                policy=policy,
                params=params,
                primary_available=primary_available,
                long_prefill_available=long_prefill_available,
            ),
        )
        branch = str(result.get("route_branch") or "short")
        hints_obj = result.get("cache_affinity_hints")
        if isinstance(hints_obj, dict) and resolved_policy.long_prefill_role:
            if branch == "short" and resolved_policy.long_prefill_role != resolved_policy.short_prefill_role:
                hints_obj["excluded_target_roles"] = [resolved_policy.long_prefill_role]
            elif branch == "long" and resolved_policy.short_prefill_role != resolved_policy.long_prefill_role:
                hints_obj["excluded_target_roles"] = [resolved_policy.short_prefill_role]
        if modality_count == 0:
            result[f"to_{branch}_prefill_text"] = True
        defer_encode_items = (
            modality_count > 0
            and "image_emb" not in params
            and ("image_url" in params or "image" in params)
        )
        encode_fields = (
            "image",
            "image_url",
            "modality_hash_id",
            "modality_token_len",
            "modality_offset",
            "modality_source_length",
            "pad_token_id",
        )
        for field_name, field_value in params.items():
            if field_value is None or field_name in result or field_name.startswith("_"):
                continue
            if defer_encode_items and (field_name in encode_fields or field_name == "hash_id"):
                continue
            result[field_name] = _flatten_forward_value(field_value)
        result = self.postprocess_cache_route_result(
            meta,
            result,
            params=params,
            policy=resolved_policy,
        )
        yield result
        if defer_encode_items:
            field_lists = {
                fname: _unwrap_list(params.get(fname))
                for fname in encode_fields
                if params.get(fname) is not None
            }
            if local_computed_hashes is not None:
                field_lists["modality_hash_id"] = local_computed_hashes
            if local_computed_lens is not None:
                field_lists["modality_token_len"] = local_computed_lens
            for item_idx in range(modality_count):
                item_payload = {}
                for fname, values in field_lists.items():
                    if item_idx < len(values) and values[item_idx] is not None:
                        item_payload[fname] = values[item_idx]
                    elif len(values) == 1 and values[0] is not None:
                        item_payload[fname] = values[0]
                if item_payload:
                    yield item_payload

    def _initialize_native_cache_route(self):
        """Bind native Rust `entry.cache_route` forward at startup so hot requests never cross Python/GIL."""
        for hook_name in (
            "cache_route",
            "estimate_modality_meta",
            "decide_cache_route_branch",
            "postprocess_cache_route_result",
        ):
            bound = getattr(self, hook_name)
            if getattr(bound, "__func__", bound) is not getattr(EntryImpl, hook_name):
                return
        node = f"{self.name}.interface.cache_route"
        rows = [
            (gid, plan.config_for(node))
            for gid, plan in (self.plans or {}).items()
            if node in plan.interface_nodes
        ]
        if not rows:
            return
        from omni_flow.compute_flow.entry.cache_route import (
            resolve_data_flow_namespace,
            resolve_data_flow_parameter_identity,
        )
        default_impl = getattr(self, "ENTRY_ROUTE_POLICY", "entry.cache_route") or "entry.cache_route"

        def _node_load_balance_spec(plan_obj, role_name: Optional[str], iface_name: str):
            if not role_name or not iface_name or plan_obj is None:
                return None
            node_def = (getattr(plan_obj, "interface_nodes", None) or {}).get(
                f"{role_name}.interface.{iface_name}"
            )
            lb = getattr(node_def, "load_balance", None) if node_def is not None else None
            if lb is None:
                return None
            lb_name = str(getattr(lb, "name", "") or (lb.get("name") if isinstance(lb, Mapping) else ""))
            details = getattr(lb, "details", None) if not isinstance(lb, Mapping) else lb.get("details")
            spec = dict(details) if isinstance(details, Mapping) else {}
            kind = lb_name[:-len("LoadBalance")] if lb_name.endswith("LoadBalance") else lb_name
            if not kind:
                return None
            if kind in ("RoundRobin", "Broadcast", "Keyed", "Session", "Custom"):
                spec["type"] = kind
            else:
                spec["type"] = "Custom"
                spec.setdefault("name", kind)
            if lb_name in ("KeyedLoadBalance", "SessionLoadBalance"):
                spec.setdefault("route_key", "req.session_id")
                spec.setdefault("keep_sequential_order", lb_name == "SessionLoadBalance")
            return spec

        bindings = {}
        for gid, graph_cfg in rows:
            plan_obj = (self.plans or {}).get(gid)
            node_cfg, policy, backend_cfg = self.resolve_cache_route_config(graph_cfg, live=False)
            namespace = resolve_data_flow_namespace(backend_cfg, self.resource_config)
            native_rev = os.environ.get("OMNI_FLOW_V2_NATIVE_REVISION") or ""
            if not native_rev and getattr(self.memory_manager, "revision", None):
                native_rev = str(self.memory_manager.revision)
            parameter, revision, schema, component = resolve_data_flow_parameter_identity(
                policy=policy,
                backend_config=backend_cfg,
                resource_config=self.resource_config,
                native_revision=native_rev,
            )
            policy_impl = str(node_cfg.get("route_policy_implementation") or default_impl)
            logical_gp = str(node_cfg.get("global_parameter") or policy.parameter)
            primary_iface = str(node_cfg.get("primary_interface") or "generate")
            secondary_iface = str(node_cfg.get("secondary_interface") or "generate")
            downstream_iface = str(node_cfg.get("downstream_interface") or "generate")
            modality_meta_mode = str(
                node_cfg.get("modality_meta_mode")
                or os.environ.get("OMNI_FLOW_CACHE_ROUTE_MEDIA_MODE")
                or "auto"
            ).strip().lower()
            media_layout = node_cfg.get("media_layout")
            if not isinstance(media_layout, Mapping):
                media_layout = self.resolve_media_layout_spec("image")
            native_cfg = {
                "namespace": namespace,
                "primary_interface": primary_iface,
                "secondary_interface": secondary_iface,
                "downstream_interface": downstream_iface,
                "short_prefill_role": policy.short_prefill_role,
                "long_prefill_role": policy.long_prefill_role,
                "decode_role": policy.decode_role,
                "global_parameter": logical_gp,
                "parameter": parameter,
                "revision": revision,
                "schema": schema,
                "component": component,
                "page_tokens": policy.page_tokens,
                "macro_page_tokens": policy.macro_page_tokens,
                "session_routing_enabled": policy.session_routing_enabled,
                "top_k": policy.top_k,
                "probe_timeout_ms": policy.probe_timeout_ms,
                "short_max_uncached_tokens": policy.short_max_uncached_tokens,
                "warm_hit_ratio_threshold": policy.warm_hit_ratio_threshold,
                "route_policy_implementation": policy_impl,
                "modality_meta_mode": modality_meta_mode,
            }
            if isinstance(media_layout, Mapping):
                native_cfg["media_layout"] = dict(media_layout)
            if (
                "secondary_feedback_to_primary" in node_cfg
                and node_cfg["secondary_feedback_to_primary"] is not None
            ):
                native_cfg["secondary_feedback_to_primary"] = bool(
                    node_cfg["secondary_feedback_to_primary"]
                )
            for key, role_name, iface_name in (
                ("primary_load_balance", policy.short_prefill_role, primary_iface),
                ("secondary_load_balance", policy.long_prefill_role, secondary_iface),
                ("downstream_load_balance", policy.decode_role, downstream_iface),
            ):
                lb_spec = _node_load_balance_spec(plan_obj, role_name, iface_name)
                if lb_spec is not None:
                    native_cfg[key] = lb_spec
            media_store = getattr(self, "_media_store", None)
            blob_reader_fn = getattr(media_store, "native_read_service", None)
            blob_service = blob_reader_fn() if callable(blob_reader_fn) else None
            bindings[(gid, node)] = self.bind_rust_implementation(
                policy_impl,
                native_cfg,
                forward_service=blob_service,
            )
        for key in list(self._engine_forward_fns):
            if isinstance(key, tuple) and len(key) == 2 and key[1] == node:
                del self._engine_forward_fns[key]
        self._engine_forward_fns.update(bindings)
        if len(bindings) == 1:
            binding = next(iter(bindings.values()))
            self._engine_forward_fns[node] = binding
            self._forward_fns[node] = binding
        else:
            self._engine_forward_fns.pop(node, None)
            self._forward_fns.pop(node, None)
        self._forward_legacy[node] = False

    cache_route._omni_initialize = _initialize_native_cache_route


class TtsEntry(EntryImpl):
    """OpenAI-compatible TTS protocol adapter on the common entry lifecycle."""

    WEBUI_API = "openai_audio_speech"
    DEFAULT_SAMPLE_RATE = _DEFAULT_TTS_SAMPLE_RATE
    ALLOW_UNCONDITIONED_TEXT_SPLIT = True

    @staticmethod
    def _has_voice_conditioning(body: Dict) -> bool:
        raise TypeError("Entry inference _has_voice_conditioning requires the native speech request policy")

    def split_request_text(self, body: Dict, text: object) -> List[str]:
        raise TypeError("Entry inference split_request_text requires the native speech request policy")

    def __init__(self, graph_path, config: Dict, **kwargs) -> None:
        super().__init__(graph_path=graph_path, config=config,
                         auto_start_outer_http=False, **kwargs)
        self.start_outer_http(
            outer_http_host=os.environ.get("OMNI_FLOW_TTS_HTTP_HOST", _DEFAULT_TTS_HTTP_HOST),
            outer_http_port=int(os.environ.get("OMNI_FLOW_TTS_HTTP_PORT", str(_DEFAULT_TTS_HTTP_PORT))),
            extra_routes=(("POST", "/v1/audio/speech", self._speech),),
        )

    from .native_route import RustHttpRoute as _RustHttpRoute
    _speech = _RustHttpRoute(
        "entry.speech_http", graphs=("speech",), config=lambda entry: _native_speech_config(entry),
        hooks=("graph_audio_response", "audio_pcm16_bytes", "audio_wav_bytes"),
    )


def _native_speech_config(entry):
    from omni_flow.utils.native_runtime.hook_adapters import is_default_hook
    for name in ("split_request_text", "_has_voice_conditioning"):
        if not is_default_hook(getattr(entry, name), getattr(TtsEntry, name)):
            raise TypeError(f"native speech HTTP cannot bypass Python override {name}; bind an explicit Rust HTTP implementation")
    return dict(graph="speech", sample_rate=entry.DEFAULT_SAMPLE_RATE,
                allow_unconditioned_text_split=entry.ALLOW_UNCONDITIONED_TEXT_SPLIT,
                cancel_pre_call=getattr(entry, "DEFAULT_CANCEL_PRE_CALL", True))


# Explicit dependencies of default Python methods replaced by native HTTP or
# graph routes. Checking only an outer default misses actual business overrides
# called by that default (for example cancel_session -> cancel_graph_call).
# Startup factories and callbacks that native routes still invoke are separate:
# _native_origin_plan, materialize and media retain their actual bound callable.
_NATIVE_REPLACED_HOOK_DEPENDENCIES = {
    "_handle_openai_chat": ("_apply_openai_request_defaults", "_build_openai_graph_request",
                            "chat_output_options", "_handle_http_request"),
    "_handle_openai_transcription": ("_build_openai_graph_request", "_handle_http_request"),
    "_apply_openai_request_defaults": ("_openai_model_config",),
    "_build_openai_graph_request": ("_openai_model_config",),
    "_handle_http_request": ("graph_http_control_response", "graph_http_terminal_policy",
                              "is_graph_http_cancel_result", "resolved_graph_result_payload",
                              "graph_http_output_text", "graph_http_output_token_count",
                              "graph_http_wait_payload", "graph_http_finish_payload",
                              "_write_graph_http_chunk", "graph_call_with_cancel"),
    "resolved_graph_result_payload": ("graph_result_payload", "_call_memory_manager", "_playback_registry"),
    "graph_http_wait_payload": ("all_to_list", "audio_pcm16_bytes"),
    "graph_http_finish_payload": ("all_to_list",),
    "graph_http_control_response": ("graph_http_cancel_session_ids", "cancel_session"),
    "cancel_session": ("cancel_graph_call",),
    "start_graph_call": ("_prepare_entry_graph_inputs", "_start_origin_ticket"),
    "graph_call_with_cancel": ("_prepare_entry_graph_inputs", "_start_origin_ticket"),
    "_prepare_entry_graph_inputs": ("_playback_registry",),
    "_start_origin_ticket": ("_gen_gc_id",),
}


def _native_replaced_hook_names(roots):
    """Startup-only closure of replaced defaults, preserving inspection order."""
    seen = set()
    names = []

    def visit(name):
        if name in seen:
            return
        seen.add(name)
        names.append(name)
        for dependency in _NATIVE_REPLACED_HOOK_DEPENDENCIES.get(name, ()):
            visit(dependency)

    for name in roots:
        visit(name)
    return tuple(names)


# Capture actual default identities once; inheritance, user decorators and
# instance overrides remain business adapters. Verified Ray instrumentation is
# resolved by the shared is_default_hook contract, not __wrapped__ guessing.
_NATIVE_HTTP_DEFAULT_HOOKS = {
    name: getattr(getattr(EntryImpl, name), "__func__", getattr(EntryImpl, name))
    for name in _native_replaced_hook_names((
        "_handle_openai_chat", "_handle_openai_transcription", "_handle_http_request",
        "_openai_session_id", "start_graph_call", "cancel_session", "_call_forward",
    ))
}

__all__ = ["EntryImpl", "TtsEntry"]

_DEFAULT_GRAPH_HTTP_MATERIALIZE = EntryImpl._materialize_graph_http_fields

_DEFAULT_GRAPH_HTTP_MEDIA = EntryImpl._openai_media_part
