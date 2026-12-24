"""LongCat request semantics and startup bindings for native generate."""
from omni_flow.compute_flow.llm.llm_backend import SglangBackend


class SglangBackendNext(SglangBackend):
    def _native_companion_hook(self):
        from omni_longcat_next_input_native import cfg_service
        return cfg_service()

    def _native_business_hook(self):
        from omni_longcat_next_input_native import output_service
        return output_service(self.memory_manager._resources.export_output_service())
