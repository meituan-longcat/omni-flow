"""Terminal worker compute fence followed by the existing native resource close."""


def prepare_worker_shutdown(bridge):
    import gc
    import torch

    scheduler = bridge.scheduler
    workers, runners = [], []
    pending = [getattr(scheduler, name, None) for name in ('tp_worker', 'draft_worker', 'model_worker')]
    while pending:
        worker = pending.pop()
        if worker is None or any(worker is old for old in workers):
            continue
        workers.append(worker)
        pending.extend(
            getattr(worker, name, None)
            for name in ('draft_worker', 'target_worker', '_draft_worker', '_target_worker')
        )
        for name in ('model_runner', 'draft_runner'):
            runner = getattr(worker, name, None)
            if runner is not None and all(runner is not old for old in runners):
                runners.append(runner)
    from .numerical_lifecycle import numerical_runners
    runners = numerical_runners(runners, caches=(getattr(bridge, 'cache', None),))
    devices = {torch.device(runner.device) for runner in runners}
    from omni_flow.compute_flow.utils.device import get_device_backend
    for device in devices:
        if device.type != 'cpu':
            get_device_backend(device).synchronize(device)
    # Bound methods may retain a model even after runner.model is detached.
    # Remove the terminal model's tensor owners too; native close continues to
    # reject any surviving DLPack view and retains its grants on that failure.
    modules = []
    for runner in runners:
        model = getattr(runner, 'model', None)
        if isinstance(model, torch.nn.Module):
            modules.extend(model.modules())
    # Attention backends also cache derived pool views (including state tracking).
    # Drop the terminal compute owners, not individual model-specific cache fields.
    for owner in workers + runners:
        for name in ('cuda_graph_runner', 'cuda_graph_runner_for_draft_extend',
                     'prefill_cuda_graph_runner', 'decode_cuda_graph_runner',
                     '_post_verify_graphs'):
            runner_obj = getattr(owner, name, None)
            if runner_obj is not None:
                cleanup = getattr(getattr(runner_obj, 'backend', None), 'cleanup', None)
                if callable(cleanup):
                    cleanup()
                cleanup = None
                setattr(owner, name, None)
        for name in ('graph_shared_output', 'eager_runner', 'uocr_greedy_graph',
                     'attn_backend', 'decode_attn_backend', 'decode_attn_backend_group',
                     'draft_attn_backend', 'draft_extend_attn_backend', 'draft_runtime'):
            if hasattr(owner, name):
                setattr(owner, name, None)
    runner_obj = cleanup = None
    for name in ('last_batch', 'cur_batch_for_debug'):
        if hasattr(scheduler, name):
            setattr(scheduler, name, None)
    for module in modules:
        module._parameters.clear()
        module._buffers.clear()
        for name, value in tuple(vars(module).items()):
            if isinstance(value, torch.Tensor):
                setattr(module, name, None)
    for runner in runners:
        runner.model = None
    modules.clear()
    model = module = value = None
    try:
        from sglang.kernels.ops.moe.fused_moe_triton_kernels import clear_b_tma_desc_cache
    except Exception:
        clear_b_tma_desc_cache = None
    if callable(clear_b_tma_desc_cache):
        clear_b_tma_desc_cache()
    caches = []
    for cache in [getattr(bridge, 'cache', None), *(getattr(runner, 'request_cache', None) for runner in runners)]:
        if cache is not None and all(cache is not old for old in caches):
            caches.append(cache)
    from sglang.srt.integration.external_pool import release_external_pool_views
    for cache in caches:
        release_external_pool_views(cache)
    # Native numerical layouts hold real tensor planes. Destroy those compute
    # references after the device fence and before asking MM to retire backing.
    from .numerical_lifecycle import release_numerical_bindings
    release_numerical_bindings(workers=workers, runners=runners, caches=caches)
    workers.clear()
    runners.clear()
    caches.clear()
    worker = runner = owner = cache = None
    if hasattr(gc, 'unfreeze') and gc.get_freeze_count() > 0:
        gc.unfreeze()
    gc.collect()
    gc.collect()


def bind_worker_shutdown(bridge):
    """Startup-only binding of the original manager owners and numerical hook."""
    import omni_flow_data_flow_v2_native as native
    from sglang.srt.integration.rpc import RpcExecutionScope
    from omni_flow.compute_flow.llm.shared_kv_and_weight import SharedKVAndWeightManager
    managers, workers = [], []
    pending = [getattr(bridge.scheduler, name, None)
               for name in ('tp_worker', 'draft_worker', 'model_worker')]
    while pending:
        worker = pending.pop()
        if worker is None or any(worker is old for old in workers):
            continue
        workers.append(worker)
        pending.extend(
            getattr(worker, name, None)
            for name in ('draft_worker', 'target_worker', '_draft_worker', '_target_worker')
        )
        for name in ('model_runner', 'draft_runner'):
            cache = getattr(getattr(worker, name, None), 'request_cache', None)
            if cache is not None and all(cache.params_manager is not old for old in managers):
                managers.append(cache.params_manager)
    if SharedKVAndWeightManager.has_instance():
        manager = SharedKVAndWeightManager.get_instance().params_manager
        if all(manager is not old for old in managers):
            managers.append(manager)
    return native.bind_worker_shutdown(bridge, prepare_worker_shutdown,
                                       managers, RpcExecutionScope.STAGE_LOCAL)
