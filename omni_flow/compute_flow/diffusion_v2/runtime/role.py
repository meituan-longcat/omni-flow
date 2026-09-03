# SPDX-License-Identifier: Apache-2.0
"""Graph-facing Role boundary for the backend-neutral diffusion runtime."""

from __future__ import annotations

import asyncio
import concurrent.futures
import inspect
from collections.abc import Mapping
from threading import RLock
from typing import Any

from omni_flow.control_flow.protocol.ids import RequestKey
from omni_flow.control_flow.roles.role import RoleImpl

from ..contracts import DiffusionRequest
from ..events import TerminalKind
from ..identity import RequestGeneration
from .abort import AbortReason
from .orchestrator import DiffusionOrchestrator, OrchestratorError
from .output import OutputFrame, StreamFrameKind


class DiffusionV2RoleError(RuntimeError):
    """Raised when graph and canonical diffusion ownership diverge."""


class DiffusionV2RoleBase(RoleImpl):
    """Thin reusable graph service around one V2 orchestrator.

    Subclasses own exactly three seams: construct the model/runtime, project a
    graph request, and publish one canonical output frame through the model's
    MemoryManager ABI.  Scheduling, batching, abort and terminal ownership stay
    in :class:`DiffusionOrchestrator`.
    """

    def __init__(
        self, name: str, graph_path: str, config: dict, **kwargs: Any
    ) -> None:
        role_config = dict(config or {})
        if int(kwargs.get("node_world_size", 1) or 1) == 1:
            master_addr = kwargs.get("master_addr")
            master_port = kwargs.get("master_port")
            backbone_params = role_config.get("llm_backbone_params")
            if master_addr and master_port is not None and backbone_params is not None:
                port = int(master_port)
                if not 1 <= port <= 65535:
                    raise ValueError(f"invalid replica master_port: {port}")
                if not isinstance(backbone_params, Mapping):
                    raise TypeError("llm_backbone_params must be a mapping")
                backbone_params = dict(backbone_params)
                # Every role replica receives a distinct launcher-owned port.
                # The resident SGLang runtime must not probe an ephemeral port
                # that may already be reserved for a concurrently starting LLM.
                backbone_params["dist_init_addr"] = f"{master_addr}:{port}"
                role_config["llm_backbone_params"] = backbone_params

        super().__init__(
            name=name, graph_path=graph_path, config=role_config, **kwargs
        )
        orchestrator = self._build_diffusion_orchestrator(role_config)
        required = (
            "submit",
            "stream",
            "abort",
            "terminal",
            "remove",
            "close",
        )
        if any(not callable(getattr(orchestrator, name, None)) for name in required):
            raise DiffusionV2RoleError("invalid diffusion orchestrator")
        self.diffusion_orchestrator = orchestrator
        self._active_diffusion: dict[RequestKey, RequestGeneration] = {}
        self._active_diffusion_lock = RLock()
        self._diffusion_generation_counter = -1
        self.start()

    def _build_diffusion_orchestrator(
        self, config: Mapping[str, Any]
    ) -> DiffusionOrchestrator:
        raise NotImplementedError

    def _project_diffusion_request(
        self, meta: Any, values: Mapping[str, Any]
    ) -> DiffusionRequest:
        raise NotImplementedError

    def _project_diffusion_frame(
        self, meta: Any, frame: OutputFrame
    ) -> Mapping[str, Any]:
        """Materialize the raw graph values for one canonical output frame.

        Implementations may copy values into MemoryManager-owned output
        buffers, but must never release ``frame`` handles or wrap the returned
        mapping. The base Role owns both operations so success and failure use
        one exactly-once lifecycle.
        """
        raise NotImplementedError

    def _release_frame(self, frame: OutputFrame, *, reason: str) -> None:
        sink = getattr(self.diffusion_orchestrator, "output_release_sink", None)
        if not callable(getattr(sink, "release", None)):
            raise DiffusionV2RoleError(
                "orchestrator cannot release an output frame"
            )
        handles = list(frame.handles)
        if frame.trajectory is not None:
            handles.extend(
                handle
                for record in frame.trajectory.records
                for handle in record.handles
            )
        released: set[str] = set()
        for handle in handles:
            if handle.handle_id in released:
                continue
            sink.release(handle, reason=reason)
            released.add(handle.handle_id)

    def _wrap_diffusion_frame_values(
        self, values: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        """Apply the graph MemoryManager ABI after projection succeeds."""

        wrap = getattr(self.memory_manager, "wrap_output_for_return", None)
        projected = wrap(dict(values)) if callable(wrap) else dict(values)
        if not isinstance(projected, Mapping):
            raise DiffusionV2RoleError(
                "MemoryManager output wrapper must return a mapping"
            )
        return projected

    def _resolve_diffusion_inputs(
        self, input_params: Mapping[str, Any]
    ) -> dict[str, Any]:
        try:
            values = self.memory_manager.get_real_tensor(input_params, flatten=True)
        except TypeError:
            values = self.memory_manager.get_real_tensor(input_params)
        if isinstance(values, list):
            values = {key: item for group in values for key, item in group.items()}
        if not isinstance(values, Mapping):
            raise DiffusionV2RoleError("diffusion graph input must be a mapping")
        return dict(values)

    @staticmethod
    def _meta_key(meta: Any) -> RequestKey:
        session_id = str(getattr(meta, "session_id", "") or "")
        gc_id = str(getattr(meta, "gc_id", "") or "")
        if not session_id or not gc_id:
            raise DiffusionV2RoleError("diffusion request requires session_id and gc_id")
        return RequestKey(session_id, gc_id)

    def _new_diffusion_generation(self, key: RequestKey) -> RequestGeneration:
        """Allocate a process-unique generation without retaining request keys."""

        if not isinstance(key, RequestKey):
            raise DiffusionV2RoleError("generation allocation requires RequestKey")
        with self._active_diffusion_lock:
            self._diffusion_generation_counter += 1
            return RequestGeneration(key, self._diffusion_generation_counter)

    async def generate(self, meta: Any, input_params: Mapping[str, Any]):
        key = self._meta_key(meta)
        request = self._project_diffusion_request(
            meta, self._resolve_diffusion_inputs(input_params)
        )
        if not isinstance(request, DiffusionRequest):
            raise DiffusionV2RoleError("request projector must return DiffusionRequest")
        generation = request.request_generation
        release_request = getattr(
            self.diffusion_orchestrator.adapter, "release_request", None
        )
        if request.request_key != key:
            if callable(release_request):
                release_request(generation)
            raise DiffusionV2RoleError(
                "canonical request identity differs from graph request"
            )
        with self._active_diffusion_lock:
            duplicate = key in self._active_diffusion
            if not duplicate:
                # Reserve before the first await.  Otherwise two generations for
                # one graph key can both enter the orchestrator and the loser
                # leaves an unreachable terminal request behind.
                self._active_diffusion[key] = generation
        if duplicate:
            if callable(release_request):
                release_request(generation)
            raise DiffusionV2RoleError("duplicate active diffusion request")
        try:
            submitted = await self.diffusion_orchestrator.submit(request)
            if submitted != generation:
                raise DiffusionV2RoleError(
                    "orchestrator changed the request generation"
                )
        except BaseException:
            release_request = getattr(
                getattr(self, "diffusion_orchestrator", None), "adapter", None
            )
            release_request = getattr(release_request, "release_request", None)
            try:
                if callable(release_request):
                    release_request(generation)
            finally:
                with self._active_diffusion_lock:
                    if self._active_diffusion.get(key) == generation:
                        self._active_diffusion.pop(key, None)
            raise
        stream = self.diffusion_orchestrator.stream(generation)
        generation_released = False

        def release_terminal_generation() -> None:
            """Release model-private state once the terminal frame is detached.

            Graph consumers are allowed to stop pulling this async generator
            after receiving the FINAL value.  Keeping request-private paged KV
            until a hypothetical next pull couples allocator progress to the
            downstream VAE latency and can create hold-and-wait deadlocks under
            cross-session concurrency.
            """

            nonlocal generation_released
            if generation_released:
                return
            terminal = self.diffusion_orchestrator.terminal(generation)
            if terminal is None:
                return
            try:
                self.diffusion_orchestrator.remove(generation)
                adapter_release = getattr(
                    self.diffusion_orchestrator.adapter, "release_request", None
                )
                if callable(adapter_release):
                    adapter_release(generation)
            finally:
                generation_released = True
                with self._active_diffusion_lock:
                    if self._active_diffusion.get(key) == generation:
                        self._active_diffusion.pop(key, None)

        try:
            async for frame in stream:
                try:
                    values = self._project_diffusion_frame(meta, frame)
                    if inspect.isawaitable(values):
                        values = await values
                    if not isinstance(values, Mapping):
                        raise DiffusionV2RoleError(
                            "frame projector must return a mapping"
                        )
                    projected = self._wrap_diffusion_frame_values(values)
                except BaseException:
                    self._release_frame(frame, reason="frame_projection_failed")
                    raise
                self._release_frame(frame, reason="frame_projection_succeeded")
                if frame.kind is StreamFrameKind.FINAL:
                    # The canonical output handles have been projected and
                    # released, and the orchestrator acknowledges frames
                    # before yielding them here.  Close the nested stream and
                    # reclaim request-private model state before downstream
                    # graph roles (for example VAE) start their own work.
                    await stream.aclose()
                    release_terminal_generation()
                yield dict(projected)
            if not generation_released:
                terminal = self.diffusion_orchestrator.terminal(generation)
                if terminal is None:
                    raise DiffusionV2RoleError(
                        "diffusion stream ended without a terminal event"
                    )
                if terminal.kind is TerminalKind.FAILED:
                    error = terminal.error
                    detail = (
                        "unknown failure"
                        if error is None
                        else f"{error.code.value}: {error.message}"
                    )
                    raise DiffusionV2RoleError(
                        f"diffusion request failed: {detail}"
                    )
                if terminal.kind is TerminalKind.ABORTED:
                    raise DiffusionV2RoleError("diffusion request was aborted")
        finally:
            # An HTTP/graph consumer may close this outer generator before the
            # nested orchestrator stream reaches its terminal.  Close it
            # explicitly so its ITERATOR_CLOSED abort runs immediately rather
            # than depending on async-generator garbage collection.
            await stream.aclose()
            if not generation_released:
                release_terminal_generation()

    async def generate_image(self, meta: Any, input_params: Mapping[str, Any]):
        """Image-graph entry point backed by the same V2 request lifecycle."""

        stream = self.generate(meta, input_params)
        try:
            async for frame in stream:
                yield frame
        finally:
            await stream.aclose()

    async def cancel_generate(self, session_id: str, gc_id: str) -> None:
        key = RequestKey(str(session_id), str(gc_id))
        with self._active_diffusion_lock:
            generation = self._active_diffusion.get(key)
        if generation is None:
            return
        try:
            await self.diffusion_orchestrator.abort(
                generation, reason=AbortReason.CLIENT
            )
        except OrchestratorError:
            # A normal completion may race cancellation discovery.  Re-read
            # terminal state; only suppress the already-removed case.
            with self._active_diffusion_lock:
                if self._active_diffusion.get(key) is generation:
                    raise

    async def cancel_generate_image(self, session_id: str, gc_id: str) -> None:
        """Image-graph abort entry point sharing the V2 generation identity."""

        await self.cancel_generate(session_id, gc_id)

    async def stop_async(self) -> None:
        await self.diffusion_orchestrator.close()
        with self._active_diffusion_lock:
            active = tuple(self._active_diffusion.items())
        for key, generation in active:
            terminal = self.diffusion_orchestrator.terminal(generation)
            if terminal is not None:
                try:
                    self.diffusion_orchestrator.remove(generation)
                    release_request = getattr(
                        self.diffusion_orchestrator.adapter,
                        "release_request",
                        None,
                    )
                    if callable(release_request):
                        release_request(generation)
                finally:
                    with self._active_diffusion_lock:
                        if self._active_diffusion.get(key) == generation:
                            self._active_diffusion.pop(key, None)
        await super().stop_async()

    def stop(self) -> None:
        if not getattr(self, "_started", False):
            return
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise RuntimeError(
                "DiffusionV2RoleBase.stop() cannot run inside an event loop; "
                "use await stop_async()"
            )
        worker_loop = getattr(getattr(self, "http_server", None), "worker_loop", None)
        if worker_loop is not None and worker_loop.is_running():
            future = asyncio.run_coroutine_threadsafe(self.stop_async(), worker_loop)
            try:
                future.result(timeout=10.0)
            except concurrent.futures.TimeoutError:
                future.cancel()
                raise RuntimeError("diffusion V2 shutdown timed out") from None
            return
        asyncio.run(self.stop_async())


__all__ = ("DiffusionV2RoleBase", "DiffusionV2RoleError")
