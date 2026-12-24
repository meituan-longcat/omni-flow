"""OmniFlow startup bindings for SGLang native numerical execution and slot release."""
import types

from omni_flow.compute_flow.llm.backends.sglang.accepted_state_forward import build_accepted_state_forward
from sglang.srt.integration.request_runtime import numerical_implementation


def _native_state_translation(pool):
    table = getattr(pool, "_external_mamba_v2p", None)
    if table is None:
        return None
    return (
        table,
        pool._external_mamba_source_group,
        getattr(pool, "_external_mamba_reserved_workspace", 0),
        list(pool._external_mamba_padding_pairs),
        pool.mamba_allocator.size,
    )


def bind_numerical_slot_release(pool):
    import omni_flow_data_flow_v2_native as native

    methods = [pool.free, pool.free_rows]
    auxiliary = getattr(pool, "_aux_cache", None)
    if auxiliary is not None:
        methods.append(auxiliary.free)
    allocator = getattr(pool, "mamba_allocator", None)
    mamba = None
    if allocator is not None:
        if not getattr(allocator, "requires_request_slots", False):
            raise TypeError(
                "external numerical row recycling requires an explicit native-grant slot allocator"
            )
        mamba = pool.free_mamba_cache
        methods.extend((mamba, allocator.free))
        state = getattr(pool, "state", None)
        if state is not None and hasattr(state, "release"):
            methods.append(state.release)
    return native.NativeNumericalSlotRelease(pool.free, mamba, methods)


def bind_native_numerical_sampler(runner):
    import omni_flow_data_flow_v2_native as native

    custom = getattr(runner.model, "sample", None)
    if custom is not None and not callable(custom):
        raise TypeError("model.sample must be callable")
    feedback = getattr(runner.request_cache, "speculative_feedback_contract", None)
    enable_overlap = not bool(
        getattr(getattr(runner, "server_args", None), "disable_overlap_schedule", True)
    )
    runner._omni_numerical_sampler = native.NativeNumericalSampler(
        runner.sample,
        runner.model,
        custom,
        runner.request_cache.standard_sample_outputs,
        feedback.outputs if feedback is not None else None,
        enable_overlap=enable_overlap,
    )


def bind_numerical_driver(runner, cache, scheduler_bridge):
    import torch
    import omni_flow_data_flow_v2_native as native
    from .checkpoint_buffers import bind_numerical_layout

    numerical = numerical_implementation(runner)
    layout = bind_numerical_layout(cache)
    pool = runner.req_to_token_pool
    state_pool = getattr(pool, "mamba_pool", None)
    state_group = state_pool.external_state_resource_group if state_pool is not None else None
    translate = getattr(pool, "translate_mamba_indices", None) if state_pool is not None else None
    from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer

    capturer = get_global_experts_capturer()
    if capturer is not None:
        from sglang.srt.state_capturer.base import BaseTopkCapturer
        from sglang.srt.state_capturer.routed_experts import RoutedExpertsCapturer

        for name, implementation in (
            ("on_forward_end", BaseTopkCapturer.on_forward_end),
            ("get_topk", BaseTopkCapturer.get_topk),
            ("_get_local_slice", RoutedExpertsCapturer._get_local_slice),
        ):
            actual = getattr(capturer, name)
            if (
                getattr(actual, "__self__", None) is not capturer
                or getattr(actual, "__func__", None) is not implementation
            ):
                raise TypeError(
                    "actual token capturer requires an explicit numerical implementation binding"
                )
    from omni_flow.compute_flow.utils.device import resolve_stream_ptr
    token_layout = (
        native.NativeTokenOutputLayout(
            "routed_experts",
            capturer.host_cache.buffer,
            pool.req_to_token,
            stream=(
                resolve_stream_ptr(device=cache.run_device)
                if torch.device(cache.run_device).type != "cpu"
                else None
            ),
        )
        if capturer is not None
        else None
    )
    cache._native_numerical_driver_scheduler = scheduler_bridge

    def _maybe_staged_forward_session(batch, reqs, ranges):
        emitter = getattr(cache, "_stage_emitter", None)
        schedule = getattr(cache, "_stage_schedule", None)
        dispatcher = getattr(cache, "_stage_wave_dispatcher", None)
        if emitter is None or schedule is None or not callable(dispatcher) or not reqs:
            return None
        mode = getattr(batch, "forward_mode", None)
        if mode is None or not callable(getattr(mode, "is_extend", None)) or not mode.is_extend():
            return None
        page_size = int(getattr(cache, "page_size", 0) or 0)
        if page_size <= 0:
            return None
        from omni_flow.compute_flow.llm.staged_transfer import (
            MultiStagedPrefillSession,
            StagedPrefillSession,
        )
        stage_param = getattr(cache, "_stage_parameter", None)
        stage_rev = getattr(cache, "_stage_revision", None)
        stage_schema = str(getattr(cache, "_stage_schema", "native-paged-v2"))
        sessions = []
        for idx, req in enumerate(reqs):
            if idx >= len(ranges):
                break
            prepared = getattr(req, "native_prepared_request", None)
            if prepared is None or not callable(getattr(prepared, "staged_preload_coordinates", None)):
                continue
            coords = prepared.staged_preload_coordinates()
            if coords is None:
                continue
            owner_epoch, owner_id, kv_req_id, prefix_len, prefill_len, page_ids = coords
            if not page_ids or int(kv_req_id) <= 0:
                continue
            begin, count = ranges[idx]
            if int(count) <= 0:
                continue
            begin_tokens = int(begin)
            end_tokens = begin_tokens + int(count)
            prefill_len_int = int(prefill_len)
            prefix_len_int = int(prefix_len)
            is_terminal_chunk = end_tokens >= prefill_len_int
            # Only stream pages whose tokens actually finish in this extend chunk:
            # - Full pages completed in this chunk: `[pages_start, full_pages_end)`
            # - Plus the terminal partial tail page (when `prefill_len % page_size != 0`
            #   and `page_ids` includes its canonical tail page ID) on the terminal chunk.
            pages_start = max(prefix_len_int, begin_tokens) // page_size
            pages_end = end_tokens // page_size
            page_valid_tokens = []
            if is_terminal_chunk and prefill_len_int % page_size != 0:
                tail_page_idx = prefill_len_int // page_size
                if tail_page_idx < len(page_ids) and tail_page_idx >= pages_start:
                    pages_end = max(pages_end, tail_page_idx + 1)
                    page_valid_tokens.append(
                        (int(page_ids[tail_page_idx]), int(prefill_len_int % page_size), page_size)
                    )
            pages_end = min(pages_end, len(page_ids))
            if pages_end <= pages_start:
                continue
            stream_page_ids = [int(pid) for pid in page_ids[pages_start:pages_end]]
            if not stream_page_ids:
                continue
            req_id_val = int(kv_req_id)
            owner_val = (int(owner_epoch), int(owner_id))
            # Derive a distinct positive `stream_id` per completed page-range wave
            # so multi-chunk prefills commit each completed page slice cleanly
            # as soon as its last layer finishes without colliding across chunks.
            chunk_stream_id = (req_id_val << 16) | (pages_start & 0xFFFF)
            if chunk_stream_id <= 0:
                chunk_stream_id = req_id_val

            def _req_dispatch(wave, _req_id=req_id_val, _owner=owner_val):
                payload = dict(wave)
                payload["request_id"] = _req_id
                payload["owner"] = _owner
                return dispatcher(payload)

            sessions.append(
                StagedPrefillSession(
                    emitter=emitter,
                    schedule=schedule,
                    stream_id=chunk_stream_id,
                    page_ids=stream_page_ids,
                    page_offset=pages_start,
                    page_valid_tokens=page_valid_tokens,
                    parameter=stage_param,
                    revision=stage_rev,
                    schema=stage_schema,
                    is_terminal_chunk=is_terminal_chunk,
                    commit_on_complete=True,
                    dispatch_wave=_req_dispatch,
                )
            )
        if not sessions:
            return None
        if len(sessions) == 1:
            return sessions[0]
        return MultiStagedPrefillSession(emitter=emitter, sessions=sessions)

    cache._native_numerical_driver = native.NativeNumericalDriver(
        scheduler_bridge,
        numerical,
        runner._maybe_execute_deferred_mamba_cow_and_clear,
        layout,
        getattr(cache, "request_rank", cache.tp_rank),
        str(cache.run_device),
        cache.page_size,
        bool(cache.enable_omni_kv_cache),
        state_group,
        translate,
        [spec.name for spec in cache.input_tensor_specs],
        cache._allocate_batch_input_buffers,
        getattr(runner.model, "fill_input_buffer_prefill", None),
        getattr(runner.model, "fill_input_buffer_decode", None),
        list(cache.multimodal_pad_token_ids),
        "input_embs" in cache.feedback_keys,
        output_bindings=[
            ("hidden_states", ["logits_output", "hidden_states"], True, "hidden_states"),
            ("*", ["logits_output", "customized_info"], False, "customized_info"),
        ],
        token_output_layout=token_layout,
        resource_input_names=[
            spec.name for spec in cache.input_cache_init_info_list if spec.name != "input_ids"
        ],
        state_translation=_native_state_translation(pool),
        # SGLang v1.0.0 initializes FutureMap and relays feedback on both
        # overlap and non-overlap schedulers; native input preparation still
        # verifies the per-batch _omni_future_resolved marker and falls back
        # to MM restore for any retracted, chunked, or un-relayed rows.
        overlap_feedback=True,
        overlap_feedback_names=[
            "sequence_input_ids",
            *(spec.name for spec in getattr(cache, "feedback_specs", ())),
        ],
        fill_decode_batch=getattr(runner.model, "fill_input_buffer_decode_batch", None),
        staged_forward_hook=_maybe_staged_forward_session,
        prepare_speculative_inputs=(
            cache.prepare_speculative_inputs
            if getattr(cache, "speculative_feedback_contract", None) is not None
            else None
        ),
    )
    bind_native_numerical_sampler(runner)


def bind_numerical_bundle(worker, cache):
    import omni_flow_data_flow_v2_native as native
    from .auxiliary_state_compute import finish_accepted_auxiliary_logits
    from .checkpoint_buffers import bind_numerical_layout, bind_verifier_layout

    actual = worker.forward_batch_generation
    function = getattr(actual, "__func__", None)
    binding = getattr(function, "__omni_numerical_bundle__", None)
    if (
        not isinstance(binding, tuple)
        or len(binding) != 2
        or binding[0] is not function
        or getattr(actual, "__self__", None) is not worker
    ):
        raise TypeError("actual speculative stage requires an explicit numerical bundle binding")
    auxiliary = []
    for view in getattr(cache, "_native_draft_views", ()):
        runner = view.model_runner
        actual_forward = runner.forward
        forward_function = getattr(actual_forward, "__func__", None)
        forward_binding = getattr(forward_function, "__omni_numerical_forward__", None)
        if (
            not isinstance(forward_binding, tuple)
            or len(forward_binding) != 2
            or forward_binding[0] is not forward_function
            or getattr(actual_forward, "__self__", None) is not runner
        ):
            raise TypeError(
                "actual auxiliary forward requires an explicit numerical implementation binding"
            )
        pool = runner.req_to_token_pool
        materialized = bool(getattr(view, "accepted_state_materialization", False))
        state = getattr(pool, "mamba_pool", None) if materialized else None
        group = state.external_state_resource_group if state is not None else None
        layout = bind_numerical_layout(view, include_auxiliary=False)
        driver = native.NativeNumericalDriver(
            cache._native_numerical_driver_scheduler,
            types.MethodType(forward_binding[1], runner),
            runner._maybe_execute_deferred_mamba_cow_and_clear,
            layout,
            getattr(cache, "request_rank", cache.tp_rank),
            str(cache.run_device),
            cache.page_size,
            bool(cache.enable_omni_kv_cache),
            group,
            getattr(pool, "translate_mamba_indices", None) if state is not None else None,
            auxiliary=True,
            state_translation=_native_state_translation(pool) if materialized else None,
        )
        view._native_numerical_driver = driver
        if materialized:
            auxiliary.append((driver, runner, layout))
    worker._omni_numerical_bundle = native.NativeNumericalBundleDriver(
        cache._native_numerical_driver,
        types.MethodType(binding[1], worker),
        cache.model_runner,
        auxiliary,
        bind_numerical_layout(cache, include_auxiliary=False),
        bind_verifier_layout(cache),
        cache.model_runner._omni_numerical_sampler,
        build_accepted_state_forward,
        finish_accepted_auxiliary_logits,
        worker.speculative_num_draft_tokens,
    )


_PP_INVOCATIONS_BY_ITER = {}


def bind_numerical_result(batch, result):
    from omni_flow_data_flow_v2_native import NativeNumericalInvocation

    NativeNumericalInvocation.bind_result(batch, result)
    invocation = getattr(result, "_omni_numerical_invocation", None)
    forward_iter = getattr(batch, "forward_iter", None)
    if invocation is not None and forward_iter is not None:
        _PP_INVOCATIONS_BY_ITER[int(forward_iter)] = invocation


def validate_numerical_result(batch, result):
    from omni_flow_data_flow_v2_native import NativeNumericalInvocation

    if getattr(result, "_omni_numerical_invocation", None) is None:
        forward_iter = getattr(batch, "forward_iter", None)
        if forward_iter is not None:
            saved = _PP_INVOCATIONS_BY_ITER.pop(int(forward_iter), None)
            if saved is not None:
                result._omni_numerical_invocation = saved
    else:
        forward_iter = getattr(batch, "forward_iter", None)
        if forward_iter is not None:
            _PP_INVOCATIONS_BY_ITER.pop(int(forward_iter), None)
    NativeNumericalInvocation.validate_result(batch, result)
