"""Startup numerical endpoint binding; resource execution is native."""


def native_tensor_endpoint(function=None, *, prepared_only=False):
    """Bind SGLang worker context to the generic native tensor fence."""
    from omni_flow.data_flow.client.forward.external import native_tensor_endpoint as endpoint

    def resolve_context(cache_class):
        return (cache_class.get_instance().params_manager._native_client,
                cache_class._tp_worker.model_runner.device)

    return endpoint(function, resolve_context=resolve_context, prepared_only=prepared_only)
