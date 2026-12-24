"""Numerical storage constraints, independent of MM lifetime ownership.

These flags describe frozen model layout. They never allocate, retain, release
or arbitrate shared storage; that remains the global-parameter manager's job.
"""


def mark_shared_storage(model):
    for module in model.modules():
        module._omni_shared_storage = True
        # Explicit numerical mutation policy; no MM owner or model reference
        # is captured. Engine update entry points call this before any write.
        module._external_weight_mutation_guard = require_mutable_storage
    return model


def require_mutable_storage(model):
    modules = tuple(model.modules())
    if any(getattr(module, '_omni_shared_storage', False) for module in modules):
        raise ValueError('shared model storage must be finalized before publication; mutation is forbidden')
    if any(getattr(module, '_omni_graph_storage_bound', False) for module in modules):
        raise ValueError('close graph bindings before mutating model storage')


def require_static_storage(model):
    modules = model.modules() if callable(getattr(model, 'modules', None)) else ()
    if any(getattr(module, '_omni_offloaded_storage', False) for module in modules):
        raise ValueError('offloaded model storage cannot be captured as a static CUDA graph')



def clear_external_weight_views(model):
    """Drop declared numerical aliases after the caller closes compute admission.

    Call on the existing compute owner after its final queued submission. Hooks
    are synchronous, local and idempotent: they clear only that module's cached
    tensor views, never MM handles or resources. The caller must still submit
    the actual CUDA/IO fence to Rust and await native retirement; clearing these
    Python references is not a physical-completion receipt.
    """
    import inspect
    modules = tuple(model.modules())
    for module in modules:
        hook = getattr(module, 'release_external_weight_views', None)
        if hook is not None:
            if not callable(hook) or inspect.iscoroutinefunction(hook):
                raise TypeError('external weight-view release must be synchronous local computation')
            result = hook()
            if inspect.isawaitable(result):
                if inspect.iscoroutine(result):
                    result.close()
                raise TypeError('external weight-view release cannot submit asynchronous resource work')
    for module in modules:
        module._parameters.clear()
        module._buffers.clear()
