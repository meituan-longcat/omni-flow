# SPDX-License-Identifier: Apache-2.0
"""Graph-facing Role boundary for the backend-neutral diffusion runtime."""

from __future__ import annotations

from omni_flow.compute_flow.utils.resource_program import resource_program
from omni_flow.compute_flow.utils.request_cancellation import await_uninterruptible
from omni_flow.utils.native_runtime.calls import adapter_call, invoke_business, run_owned
from omni_flow.utils.native_runtime.callbacks import is_async_coroutine_callable
from omni_flow.utils.native_runtime.hook_adapters import require_async_override

import asyncio
import logging
from collections.abc import Mapping
from typing import Any
import omni_flow_data_flow_v2_native as _native
from omni_flow.utils.native_runtime.asyncio import call_native

from omni_flow.control_flow import native as _control_native
from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.control_flow.sdk.role import RoleImpl

from ..contracts import DiffusionRequest
from ..identity import RequestGeneration
from .abort import AbortReason
from .orchestrator import DiffusionOrchestrator, OrchestratorError
from .output import OutputFrame, StreamFrameKind


_LOGGER = logging.getLogger(__name__)


class DiffusionV2RoleError(RuntimeError):
    """Raised when graph and canonical diffusion ownership diverge."""


class DiffusionV2RoleBase(RoleImpl):
    _DEFAULT_HEALTH_STALL_TIMEOUT_S = 300.0
    """Thin reusable graph service around one V2 orchestrator.

    Subclasses own exactly three seams: construct the model/runtime, project a
    graph request, and publish one canonical output frame through the model's
    MemoryManager ABI.  Scheduling, batching, abort and terminal ownership stay
    in :class:`DiffusionOrchestrator`.
    """

    # Explicit graph schema: (allocation-name prefix, flatten-last-dim, residency).
    # None means the role has no graph tensor outputs to prepare.
    graph_output_layout = None

    _interface_loadbalance = _control_native().RustImplementation("load_balance.requests.v1")

    async def _prepare_graph_outputs(self, meta, request):
        if self.graph_output_layout is None:
            return
        import math
        import torch
        prefix, flatten, device = self.graph_output_layout
        specs = []
        for product in request.output.products:
            shape = tuple(product.shape)
            if flatten:
                shape = (math.prod(shape[:-1]), shape[-1])
            specs.append(dict(param_name=prefix + product.product_id,
                req_id=meta.gc_id, session_id=meta.session_id, shape=shape,
                dtype=getattr(torch, product.dtype), device=device))
        from omni_flow.data_flow.client.types import ACCELERATOR_REPLICAS_DEVICE
        if device == ACCELERATOR_REPLICAS_DEVICE or isinstance(device, (list, tuple)):
            # Replica selection belongs to the MM's existing logical-output
            # interface; create_outputs accepts physical devices only.
            outputs = [await self._call_memory_manager("create_output", **spec)
                       for spec in specs]
        else:
            outputs = await self._call_memory_manager("create_outputs", outputs=specs) if specs else []
        # Views only: the native request ledger remains the lifetime authority.
        self._prepared_graph_outputs[request.request_generation.digest] = dict(
            zip((product.product_id for product in request.output.products), outputs))

    def prepared_graph_outputs(self, generation):
        return self._prepared_graph_outputs[generation.digest]

    def __init__(
        self, name: str, graph_path: str, config: dict, **kwargs: Any
    ) -> None:
        for hook in ("_resolve_diffusion_inputs", "_wrap_diffusion_frame_values"):
            if not is_async_coroutine_callable(getattr(self, hook)):
                raise TypeError(f"{hook} requires an async coroutine override")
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
        self._request_dispatch = _native.NativeRequestDispatchIndex()
        self._projection_work = _native.NativeWorkGroup()
        self._prepared_graph_outputs = _native.NativeOwnedValues()
        self.start()

    @property
    def _active_diffusion(self):
        """Diagnostic snapshot of the original native request index."""
        return self._request_dispatch.snapshot(True)

    @property
    def _preparing_diffusion(self):
        return self._request_dispatch.snapshot(False)

    @staticmethod
    def _dispatch_key(key):
        return key.session_id, key.gc_id

    def _build_diffusion_orchestrator(
        self, config: Mapping[str, Any]
    ) -> DiffusionOrchestrator:
        raise NotImplementedError

    async def _project_diffusion_request_async(
        self, meta: Any, values: Mapping[str, Any]
    ) -> DiffusionRequest:
        raise NotImplementedError

    async def _project_diffusion_frame_async(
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

    async def _wrap_diffusion_frame_values(self, values):
        """Finish native output adaptation before releasing the frame handles."""
        if self._native_physical_resources:
            projected = await self._call_memory_manager(
                "wrap_output_for_return", dict(values))
        else:
            projected = _control_native().resource_free_values(dict(values))
        if not isinstance(projected, Mapping):
            raise DiffusionV2RoleError("MemoryManager output wrapper must return a mapping")
        return projected

    async def _resolve_diffusion_inputs(self, input_params):
        if self._native_physical_resources:
            values = await self._call_memory_manager(
                "get_real_tensor", input_params, flatten=True)
        else:
            values = _control_native().resource_free_values(input_params)
        if isinstance(values, list):
            values = {key: item for group in values for key, item in group.items()}
        if not isinstance(values, Mapping):
            raise DiffusionV2RoleError("diffusion graph input must be a mapping")
        return dict(values)

    @resource_program
    def _materialize_diffusion_condition(self, generation, values, prefix_len, *, fields, device):
        from omni_flow.compute_flow.utils.request_inputs import materialize_condition_inputs
        # History leases belong to the graph's admitted request. A derived label
        # has no native admission, and eager release would drain other leases
        # owned by this request before diffusion has finished using them.
        request = generation.request_key
        result = yield from materialize_condition_inputs.steps(
            self.memory_manager, values=values, field_map=fields,
            end=prefix_len, device=device, session_id=request.session_id,
            req_id=request.gc_id)
        result["prefix_hash_ids"] = tuple(
            int(item) for item in result.pop("joined_hash_ids").reshape(-1).tolist())
        return result

    _materialize_diffusion_condition_async = _materialize_diffusion_condition.asynchronous

    async def _release_projected_request(self, generation):
        adapter = self.diffusion_orchestrator.adapter
        release = require_async_override(adapter, "release_request", optional=True)
        if release is not None:
            await release(generation)
        # Graph outputs may still back the original numerical IO. A failed or
        # unconfirmed release must retain them alongside the request owner.
        if self.graph_output_layout is not None:
            self._prepared_graph_outputs.remove(generation.digest)

    async def _release_admitted_resources(self, request, handle, *, generation=None, terminal=False, cancelled=False):
        await super()._release_admitted_resources(
            request, handle, generation=generation, terminal=terminal, cancelled=cancelled
        )
        if terminal and handle is not None and handle.request_id is not None:
            await self._release_mm_request_resources(
                handle.request_id,
                verify_global_integrity=not cancelled,
                release_request=True,
            )

    async def _prepare_diffusion_request(self, meta, input_params):
        import omni_flow_data_flow_v2_native as native
        key = self._meta_key(meta)
        dispatch_key = self._dispatch_key(key)
        try:
            ticket = self._request_dispatch.reserve(dispatch_key, key)
        except RuntimeError as error:
            raise DiffusionV2RoleError(str(error)) from error
        result = {}

        async def project():
            resolver = self._resolve_diffusion_inputs
            if not is_async_coroutine_callable(resolver):
                raise TypeError("_resolve_diffusion_inputs requires an async coroutine override")
            values = await invoke_business(native, resolver, (input_params,))
            projector = require_async_override(self, "_project_diffusion_request")
            request = await invoke_business(native, projector, (meta, values))
            result["request"] = request
            await self._prepare_graph_outputs(meta, request)
            return request

        async def release_preparation(request):
            await self._release_dispatch_projection(key, request.request_generation, ticket)

        async def project_owned():
            try:
                request = await run_owned(project)
                if pending.cancel_requested:
                    raise asyncio.CancelledError("diffusion input preparation cancelled")
                if isinstance(request, DiffusionRequest):
                    if self._request_dispatch.ready(dispatch_key, ticket, request.request_generation):
                        raise asyncio.CancelledError("diffusion input preparation cancelled")
                else:
                    self._request_dispatch.discard_preparation(dispatch_key, ticket)
                return request
            except BaseException as error:
                request = result.get("request")
                if isinstance(request, DiffusionRequest):
                    await release_preparation(request)
                else:
                    self._request_dispatch.discard_preparation(dispatch_key, ticket)
                # A cancelled request is settled only after its original
                # projection and release have both physically returned.
                if isinstance(error, asyncio.CancelledError):
                    return None
                raise
        try:
            pending = self._projection_work.submit(project_owned(), asyncio.get_running_loop())
        except BaseException:
            self._request_dispatch.discard_preparation(dispatch_key, ticket)
            raise
        if self._request_dispatch.attach(dispatch_key, ticket, pending):
            pending.request_cancel()
        try:
            request = await call_native(pending.cancel_join_async, _native.NativeCompletionPort)
        except asyncio.CancelledError:
            # Cancellation can arrive after business completion but before
            # its owner-loop result is delivered. Join above already fenced
            # that work; retire a successfully returned projection as well.
            if pending.succeeded():
                projected = pending.result()
                if isinstance(projected, DiffusionRequest):
                    await release_preparation(projected)
            raise
        if pending.cancel_requested and isinstance(request, DiffusionRequest):
            await release_preparation(request)
            raise asyncio.CancelledError("diffusion input preparation cancelled")
        if request is None:
            raise asyncio.CancelledError("diffusion input preparation cancelled")
        return request

    async def _release_dispatch_projection(self, key, generation, ticket=None, *, active=False,
                                           submit_failed=False, abort_reason=AbortReason.INTERNAL):
        from functools import partial
        dispatch_key = self._dispatch_key(key)
        claimed = self._request_dispatch.claim_release(dispatch_key, generation, ticket, active)
        if claimed is None:
            return
        owns_release, ticket = claimed
        if owns_release:
            try:
                steps = []
                registered = active and generation.digest in self.diffusion_orchestrator._requests
                if active and not registered and not submit_failed:
                    raise DiffusionV2RoleError("active release lost its orchestrator owner")
                if submit_failed and registered:
                    steps.append((True, partial(self.diffusion_orchestrator.abort,
                                                generation, reason=abort_reason)))
                if registered:
                    lifecycle = self.diffusion_orchestrator.request(generation).managed.lifecycle
                    steps.append((False, lifecycle._native.require_terminal))
                release = require_async_override(
                    self.diffusion_orchestrator.adapter, "release_request", optional=True)
                if release is not None:
                    steps.append((True, partial(release, generation)))
                if self.graph_output_layout is not None:
                    steps.append((False, partial(self._prepared_graph_outputs.remove,
                                                 generation.digest)))
                if registered:
                    steps.append((False, partial(self.diffusion_orchestrator.remove, generation)))
                work = self._projection_work.start_chain(
                    steps, asyncio.get_running_loop())
            except BaseException as error:
                self._request_dispatch.fail_release(dispatch_key, ticket, error)
                raise
            await call_native(self._request_dispatch.complete_release_async,
                              _native.NativeCompletionPort, key=dispatch_key,
                              token=ticket, work=work)
        else:
            await call_native(self._request_dispatch.wait_release_async,
                              _native.NativeCompletionPort, key=dispatch_key, token=ticket)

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
        return RequestGeneration(key, self._request_dispatch.next_generation())

    def _require_successful_diffusion_terminal(self, generation):
        lifecycle = self.diffusion_orchestrator.request(generation).managed.lifecycle
        try:
            lifecycle._native.require_successful_terminal()
        except _native.NativeLifecycleError as error:
            raise DiffusionV2RoleError(str(error)) from error

    async def generate(self, meta: Any, input_params: Mapping[str, Any]):
        key = self._meta_key(meta)
        request = await self._prepare_diffusion_request(meta, input_params)
        if not isinstance(request, DiffusionRequest):
            raise DiffusionV2RoleError("request projector must return DiffusionRequest")
        generation = request.request_generation
        if request.request_key != key:
            await self._release_dispatch_projection(key, generation)
            raise DiffusionV2RoleError(
                "canonical request identity differs from graph request"
            )
        if not self._request_dispatch.activate(self._dispatch_key(key), generation):
            await self._release_dispatch_projection(key, generation)
            raise asyncio.CancelledError("diffusion input preparation cancelled")
        try:
            submitted = await self.diffusion_orchestrator.submit(request)
            if submitted != generation:
                raise DiffusionV2RoleError(
                    "orchestrator changed the request generation"
                )
        except BaseException:
            self._request_dispatch.complete_submission(self._dispatch_key(key), generation, False)
            await self._release_dispatch_projection(
                key, generation, active=True, submit_failed=True)
            raise
        if not self._request_dispatch.complete_submission(self._dispatch_key(key), generation, True):
            await self._release_dispatch_projection(
                key, generation, active=True, submit_failed=True, abort_reason=AbortReason.CLIENT)
            raise asyncio.CancelledError("diffusion submission cancelled")
        stream = self.diffusion_orchestrator.stream(generation)

        async def release_terminal_generation() -> None:
            """Release model-private state once the terminal frame is detached.

            Graph consumers are allowed to stop pulling this async generator
            after receiving the FINAL value.  Keeping request-private paged KV
            until a hypothetical next pull couples allocator progress to the
            downstream VAE latency and can create hold-and-wait deadlocks under
            cross-session concurrency.
            """

            # Cancellation is delivered after native cleanup settles. The
            # original dispatch may already be gone even if this observer did
            # not resume. Query that owner instead of mirroring its state.
            if self._request_dispatch.active(self._dispatch_key(key)) is not generation:
                return
            terminal = self.diffusion_orchestrator.terminal(generation)
            if terminal is None:
                return
            await self._release_dispatch_projection(key, generation, active=True)

        tracker = self._get_health_tracker()
        progressed = False
        work_begun = False
        try:
            tracker.begin_work()
            work_begun = True
            async for frame in stream:
                try:
                    import omni_flow_data_flow_v2_native as native
                    projector = require_async_override(self, "_project_diffusion_frame")
                    values = await invoke_business(native, projector, (meta, frame))
                    if not isinstance(values, Mapping):
                        raise DiffusionV2RoleError(
                            "frame projector must return a mapping"
                        )
                    wrapper = self._wrap_diffusion_frame_values
                    if not is_async_coroutine_callable(wrapper):
                        raise TypeError("_wrap_diffusion_frame_values requires an async coroutine override")
                    projected = await invoke_business(native, wrapper, (values,))
                except BaseException:
                    self._release_frame(frame, reason="frame_projection_failed")
                    raise
                self._release_frame(frame, reason="frame_projection_succeeded")
                tracker.record_progress()
                progressed = True
                if frame.kind is StreamFrameKind.FINAL:
                    self._require_successful_diffusion_terminal(generation)
                    # The canonical output handles have been projected and
                    # released after their local ownership transfer. The graph
                    # delivery ACK remains owned by Control Flow. Close the nested stream and
                    # reclaim request-private model state before downstream
                    # graph roles (for example VAE) start their own work.
                    await stream.aclose()
                    await release_terminal_generation()
                yield dict(projected)
            if self._request_dispatch.active(self._dispatch_key(key)) is generation:
                self._require_successful_diffusion_terminal(generation)
        except BaseException as error:
            tracker.observe_error(error)
            raise
        finally:
            # An HTTP/graph consumer may close this outer generator before the
            # nested orchestrator stream reaches its terminal.  Close it
            # explicitly so its ITERATOR_CLOSED abort runs immediately rather
            # than depending on async-generator garbage collection. Keep stream
            # close and generation release isolated so a failure or second
            # cancellation during stream.aclose() never leaks dispatch state.
            if work_begun:
                tracker.end_work(progressed=progressed)
            try:
                await stream.aclose()
            finally:
                await await_uninterruptible(release_terminal_generation(), timeout_s=None)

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
        generation, preparing, ticket = self._request_dispatch.cancel(self._dispatch_key(key))
        if preparing is not None:
            preparing.request_cancel()
            await self._join_preparing_cancel(key, preparing, ticket)
            return
        if generation is None:
            return
        from functools import partial
        try:
            await call_native(self._request_dispatch.cancel_submission_async,
                              _native.NativeCompletionPort,
                              key=self._dispatch_key(key), generation=generation,
                              group=self._projection_work,
                              abort_callback=partial(self.diffusion_orchestrator.abort,
                                                     generation, reason=AbortReason.CLIENT))
        except OrchestratorError:
            # A normal completion may race cancellation discovery.  Re-read
            # terminal state; only suppress the already-removed case.
            if self._request_dispatch.active(self._dispatch_key(key)) is generation:
                raise

    async def cancel_generate_image(self, session_id: str, gc_id: str) -> None:
        """Image-graph abort entry point sharing the V2 generation identity."""

        await self.cancel_generate(session_id, gc_id)

    def _check_backend_health(self):
        tracker = self._get_health_tracker()
        external_fatal = None
        orchestrator = getattr(self, "diffusion_orchestrator", None)
        if orchestrator is not None:
            candidates = (
                getattr(orchestrator, "backend", None),
                getattr(getattr(orchestrator, "adapter", None), "backend", None),
                getattr(getattr(orchestrator, "adapter", None), "endpoint", None),
                getattr(getattr(orchestrator, "adapter", None), "runtime", None),
            )
            for candidate in candidates:
                if candidate is None:
                    continue
                status_fn = getattr(candidate, "status", None)
                if callable(status_fn):
                    try:
                        status = status_fn()
                    except Exception as error:
                        external_fatal = f"diffusion backend status check failed: {error}"
                        break
                    health = getattr(status, "health", None)
                    health_val = getattr(health, "value", health)
                    if health_val == "failed":
                        external_fatal = getattr(status, "detail", "") or "diffusion backend failed"
                        break
                is_healthy = getattr(candidate, "is_healthy", None)
                if callable(is_healthy):
                    try:
                        if not is_healthy():
                            external_fatal = "diffusion runtime unhealthy"
                            break
                    except Exception as error:
                        external_fatal = f"diffusion runtime health check failed: {error}"
                        break
            step_batches = int(getattr(orchestrator, "completed_batch_count", 0) or 0)
            previous_batches = getattr(self, "_last_diffusion_batch_count", None)
            if previous_batches is None:
                self._last_diffusion_batch_count = step_batches
                if step_batches > 0:
                    tracker.record_progress()
            elif step_batches > previous_batches:
                self._last_diffusion_batch_count = step_batches
                tracker.record_progress()
        self._observe_runtime_progress(tracker)
        running = int(getattr(getattr(self, "_admission", None), "active_request_count", 0) or 0)
        return tracker.evaluate(external_active=running, external_fatal=external_fatal).to_dict()

    async def _join_preparing_cancel(self, key, work, ticket):
        result = await call_native(work.join_async, _native.NativeCompletionPort)
        if isinstance(result, DiffusionRequest):
            await self._release_dispatch_projection(key, result.request_generation, ticket)
        await call_native(self._request_dispatch.wait_release_async,
                          _native.NativeCompletionPort,
                          key=self._dispatch_key(key), token=ticket)

    def stop(self) -> None:
        if self._started:
            super().stop()
            return
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            asyncio.run(self.stop_async())
        else:
            raise RuntimeError("Diffusion stop() requires a synchronous caller; use await stop_async()")

    async def stop_async(self) -> None:
        if not self._started:
            await self._close_diffusion()
            return
        await super().stop_async()

    async def _stop_backend_before_infrastructure(self) -> None:
        await super()._stop_backend_before_infrastructure()
        await self._close_diffusion()

    async def _close_diffusion(self) -> None:
        errors: list[BaseException] = []
        preparing = []
        for key in self._preparing_diffusion:
            _, item, ticket = self._request_dispatch.cancel(self._dispatch_key(key))
            if item is not None:
                item.request_cancel()
                preparing.append((key, item, ticket))
        if preparing:
            from functools import partial
            draining = self._projection_work.cleanup_calls([
                partial(self._join_preparing_cancel, key, item, ticket)
                for key, item, ticket in preparing], asyncio.get_running_loop())
            prep_errors = await call_native(draining.join_async, _native.NativeCompletionPort)
            if prep_errors:
                errors.extend(prep_errors)
        try:
            await self.diffusion_orchestrator.close()
        except BaseException as error:
            errors.append(error)
        active = tuple(self._active_diffusion.items())
        for key, generation in active:
            try:
                await self._release_dispatch_projection(key, generation, active=True)
            except BaseException as error:
                errors.append(error)
        try:
            await call_native(self._projection_work.close_async, _native.NativeCompletionPort)
        except BaseException as error:
            errors.append(error)
        if errors:
            if len(errors) == 1:
                raise errors[0]
            raise BaseExceptionGroup("diffusion shutdown cleanup failed", errors)


__all__ = ("DiffusionV2RoleBase", "DiffusionV2RoleError")
